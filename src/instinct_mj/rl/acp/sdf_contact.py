"""Exact capsule-to-terrain signed distance for the ``contact_violation`` termination (``VIOLATION_LINKS``: ``torso_link``).

    d_b = min_i min_{t in [0,1]} ( SDF_terrain(p_b + R_b (a_i + t (b_i - a_i))) - r_i )   (capsule i of body b: the collision capsules / spheres of the model, EXACT, ``body_spheres.segments``)

Used for:
- Real env ``body_contact_violation``: checks whether the reference torso is > ``VIOLATION_REF_CLEARANCE`` (5 cm) from the terrain so get-up / crawl frames are not treated as violations.
- World-model imagination ``contact_violation``: exact torso-terrain distance against ``VIOLATION_D`` (2 mm) with hazard ``sigmoid((VIOLATION_D - d) / VIOLATION_TAU)``.

Nabla imagination also uses the distances of the nine contact links for the
straight-through derivative of the measured contact-label reward.

The signed distance to each convex terrain geom is convex along a segment.
Only non-simplified robot collision meshes use fitted spheres.

The terrain SDF uses collision geoms of the compiled model (box, cylinder, capsule, sphere, plane, convex hull; any orientation; world pose
including the tile translation, so the same function serves every env and every tile of the arena). The geoms are bucketed in a uniform xy grid
(0.25 m cells for mesh scenes and ``CELL`` otherwise, every geom listed in each cell its bounding box, grown by the reach of the body spheres, touches); a body looks up the cell of its link origin and
evaluates only the K geoms of that cell. The gradient w.r.t. the capsule end points is the analytic SDF gradient at the minimizer (envelope theorem), kept as a custom autograd Function
so that nothing but the (segments, 3) normal and the (segments,) parameter is stored for the backward pass.

For hull-only or finite primitive-only scenes each Warp thread bounds the candidates of one segment and runs the narrow phase only on geoms that can win.
Mixed scenes use one thread per (segment, geom) pair with golden-section search on primitives or derivative bisection on convex meshes. A second kernel evaluates the analytic unit normal
of the chosen geom at the minimizer. Both launch on torch's current CUDA stream, without host synchronisation.
"""

from __future__ import annotations

import mujoco
import numpy as np
import torch
import warp as wp

from . import body_spheres

wp.init()  # idempotent

CELL = 2.0  # m
PAD_KIND = -1
_KINDS = {int(mujoco.mjtGeom.mjGEOM_PLANE): 0, int(mujoco.mjtGeom.mjGEOM_SPHERE): 1, int(mujoco.mjtGeom.mjGEOM_CAPSULE): 2, int(mujoco.mjtGeom.mjGEOM_CYLINDER): 4, int(mujoco.mjtGeom.mjGEOM_BOX): 6}
MESH = 7
_KINDS[int(mujoco.mjtGeom.mjGEOM_MESH)] = MESH
PLANE, SPHERE, CAPSULE, CYLINDER, BOX = 0, 1, 2, 4, 6

# Bodies that must never touch the terrain (``contact_violation``): the torso with the head (the G1 has no head link). The imagination ends an episode where their distance
# is below VIOLATION_D (~ the env's 1 N contact force), with the hazard sigmoid((VIOLATION_D - d) / VIOLATION_TAU).
VIOLATION_LINKS = ("torso_link",)
VIOLATION_D = 0.002  # m
VIOLATION_TAU = 0.002  # m
# Only a contact the reference does not have is a violation: the reference torso must be further than this from the terrain (get-up / crawl frames lie on it).
VIOLATION_REF_CLEARANCE = 0.05  # m


_ITERS = 24
_INV_PHI = 0.6180339887498949
_PAD = 1.0e3  # distance of a pad slot


@wp.func
def _sgn(v: float) -> float:
    r = float(0.0)  # noqa: UP018
    if v > 0.0:
        r = 1.0
    elif v < 0.0:
        r = -1.0
    return r


@wp.func
def _sdf_local(l: wp.vec3, sz: wp.vec3, kind: int) -> float:
    """Signed distance of the point l (geom frame) to a primitive of half sizes sz; same formulas (incl. the 1e-12 under the roots) as the torch reference of the tests."""
    out = float(_PAD)
    if kind == 6:  # box
        q = wp.vec3(wp.abs(l[0]) - sz[0], wp.abs(l[1]) - sz[1], wp.abs(l[2]) - sz[2])
        qc = wp.vec3(wp.max(q[0], 0.0), wp.max(q[1], 0.0), wp.max(q[2], 0.0))
        out = wp.sqrt(wp.dot(qc, qc) + 1.0e-12) + wp.min(wp.max(q[0], wp.max(q[1], q[2])), 0.0)
    elif kind == 4:  # cylinder (axis z)
        qr = wp.sqrt(l[0] * l[0] + l[1] * l[1] + 1.0e-12) - sz[0]
        qz = wp.abs(l[2]) - sz[1]
        a = wp.max(qr, 0.0)
        b = wp.max(qz, 0.0)
        out = wp.sqrt(a * a + b * b + 1.0e-12) + wp.min(wp.max(qr, qz), 0.0)
    elif kind == 2:  # capsule (axis z)
        dz = l[2] - wp.max(wp.min(l[2], sz[1]), -sz[1])
        out = wp.sqrt(l[0] * l[0] + l[1] * l[1] + dz * dz + 1.0e-12) - sz[0]
    elif kind == 1:  # sphere
        out = wp.sqrt(wp.dot(l, l) + 1.0e-12) - sz[0]
    elif kind == 0:  # plane z = 0
        out = l[2]
    return out


@wp.func
def _sdf_grad_local(l: wp.vec3, sz: wp.vec3, kind: int) -> wp.vec3:
    """Analytic gradient of ``_sdf_local`` w.r.t. l (a subgradient where the SDF is not differentiable); zero for a pad slot."""
    g = wp.vec3(0.0, 0.0, 0.0)
    if kind == 6:
        q = wp.vec3(wp.abs(l[0]) - sz[0], wp.abs(l[1]) - sz[1], wp.abs(l[2]) - sz[2])
        qc = wp.vec3(wp.max(q[0], 0.0), wp.max(q[1], 0.0), wp.max(q[2], 0.0))
        s = wp.sqrt(wp.dot(qc, qc) + 1.0e-12)
        sg = wp.vec3(_sgn(l[0]), _sgn(l[1]), _sgn(l[2]))
        g = wp.cw_mul(qc / s, sg)
        m = wp.max(q[0], wp.max(q[1], q[2]))
        if m <= 0.0:  # inside: the face of the largest (least negative) q
            if q[0] >= q[1] and q[0] >= q[2]:
                g = g + wp.vec3(sg[0], 0.0, 0.0)
            elif q[1] >= q[2]:
                g = g + wp.vec3(0.0, sg[1], 0.0)
            else:
                g = g + wp.vec3(0.0, 0.0, sg[2])
    elif kind == 4:
        r = wp.sqrt(l[0] * l[0] + l[1] * l[1] + 1.0e-12)
        qr = r - sz[0]
        qz = wp.abs(l[2]) - sz[1]
        a = wp.max(qr, 0.0)
        b = wp.max(qz, 0.0)
        s = wp.sqrt(a * a + b * b + 1.0e-12)
        gr = a / s
        gz = b / s
        if wp.max(qr, qz) <= 0.0:
            if qr >= qz:
                gr = gr + 1.0
            else:
                gz = gz + 1.0
        g = wp.vec3(gr * l[0] / r, gr * l[1] / r, gz * _sgn(l[2]))
    elif kind == 2:
        dz = l[2] - wp.max(wp.min(l[2], sz[1]), -sz[1])
        s = wp.sqrt(l[0] * l[0] + l[1] * l[1] + dz * dz + 1.0e-12)
        g = wp.vec3(l[0], l[1], dz) / s
    elif kind == 1:
        g = l / wp.sqrt(wp.dot(l, l) + 1.0e-12)
    elif kind == 0:
        g = wp.vec3(0.0, 0.0, 1.0)
    return g


@wp.func
def _sdf_at(a: wp.vec3, b: wp.vec3, t: float, p: wp.vec3, R: wp.mat33, sz: wp.vec3, kind: int) -> float:
    """SDF of the geom (pose p, R = geom_xmat, local -> world) at a + t (b - a)."""
    return _sdf_local(wp.transpose(R) * (a + t * (b - a) - p), sz, kind)


@wp.func
def _hull_distance(mesh: wp.uint64, center: wp.vec3, x: wp.vec3) -> tuple[float, wp.vec3]:
    """Distance and outward normal on one closed convex hull, in its local frame."""
    hit = wp.mesh_query_point_no_sign(mesh, x, 1.0e6)
    closest = wp.mesh_eval_position(mesh, hit.face, hit.u, hit.v)
    delta = x - closest
    dist = wp.length(delta)
    if dist < 1.0e-7:
        return 0.0, wp.mesh_eval_face_normal(mesh, hit.face)
    # For a convex solid the outside displacement belongs to the outward
    # normal cone. Its dot product with the ray from an interior point is
    # positive even at a sharp corner. An interior point projects to a face.
    if wp.dot(delta, closest - center) < 0.0:
        return -dist, -delta / dist
    return dist, delta / dist


@wp.func
def _hull_segment(mesh: wp.uint64, center: wp.vec3, a: wp.vec3, b: wp.vec3) -> tuple[float, float]:
    # The signed distance to a convex solid is convex. Its directional
    # derivative brackets the minimum, including at a change of closest face.
    v = b - a
    da, na = _hull_distance(mesh, center, a)
    if wp.dot(na, v) >= 0.0:
        return da, 0.0
    db, nb = _hull_distance(mesh, center, b)
    if wp.dot(nb, v) <= 0.0:
        return db, 1.0
    lo = float(0.0)  # noqa: UP018 - mutable Warp loop variable
    hi = float(1.0)  # noqa: UP018
    for _it in range(18):
        mid = 0.5 * (lo + hi)
        _value, normal = _hull_distance(mesh, center, a + mid * v)
        if wp.dot(normal, v) > 0.0:
            hi = mid
        else:
            lo = mid
    t = 0.5 * (lo + hi)
    dist, _n = _hull_distance(mesh, center, a + t * v)
    return dist, t


@wp.func
def _segment_bound(a: wp.vec3, b: wp.vec3, center: wp.vec3, half: wp.vec3) -> float:
    # Each component is a lower bound on abs(x - center) - half for
    # every point x on the segment. Box SDF is monotone in these three
    # arguments, including inside. The compiled box encloses the hull.
    q = wp.abs((a - center) + (b - center)) * 0.5 - wp.abs(b - a) * 0.5 - half
    return wp.length(wp.max(q, wp.vec3(0.0))) + wp.min(0.0, wp.max(q[0], wp.max(q[1], q[2])))


@wp.func
def _primitive_segment(a: wp.vec3, b: wp.vec3, p: wp.vec3, R: wp.mat33, sz: wp.vec3, kd: int) -> tuple[float, float]:
    inv = float(_INV_PHI)
    lo = float(0.0)  # noqa: UP018
    hi = float(1.0)  # noqa: UP018
    pc = hi - inv * (hi - lo)
    pd = lo + inv * (hi - lo)
    fc = _sdf_at(a, b, pc, p, R, sz, kd)
    fd = _sdf_at(a, b, pd, p, R, sz, kd)
    for _it in range(_ITERS):
        if fc < fd:  # the minimum lies in [lo, pd]
            hi = pd
            pn = hi - inv * (hi - lo)
            fn = _sdf_at(a, b, pn, p, R, sz, kd)
            pd = pc
            fd = fc
            pc = pn
            fc = fn
        else:
            lo = pc
            pn = lo + inv * (hi - lo)
            fn = _sdf_at(a, b, pn, p, R, sz, kd)
            pc = pd
            fc = fd
            pd = pn
            fd = fn
    t = 0.5 * (lo + hi)
    return _sdf_at(a, b, t, p, R, sz, kd), t


def _make_closest_segment(hulls: bool):
    """Specialize the narrow phase so primitive search does not increase mesh register use."""
    @wp.kernel
    def _closest_segment(
        A: wp.array(dtype=wp.vec3),
        B: wp.array(dtype=wp.vec3),
        cell: wp.array(dtype=wp.int32),
        count: wp.array(dtype=wp.int32),
        table: wp.array2d(dtype=wp.int32),
        pos: wp.array(dtype=wp.vec3),
        rot: wp.array(dtype=wp.mat33),
        size: wp.array(dtype=wp.vec3),
        kind: wp.array(dtype=wp.int32),
        meshes: wp.array(dtype=wp.uint64),
        center: wp.array(dtype=wp.vec3),
        half: wp.array(dtype=wp.vec3),
        d_out: wp.array(dtype=float),
        t_out: wp.array(dtype=float),
        geom: wp.array(dtype=wp.int32),
    ):
        # Batch one segment per thread. Seed the exact search with the
        # smallest box bound. Retain the original first-slot tie break.
        i = wp.tid()
        c = cell[i]
        n = count[c]
        a, b = A[i], B[i]
        best = float(1.0e30)  # noqa: UP018
        first = int(0)  # noqa: RUF046, UP018
        for k in range(n):
            g = table[c, k]
            R = wp.transpose(rot[g])
            bound = _segment_bound(R * (a - pos[g]), R * (b - pos[g]), center[g], half[g])
            if bound < best:
                best = bound
                first = k
        distance = float(_PAD)
        param = float(0.5)  # noqa: UP018
        slot = int(0)  # noqa: RUF046, UP018
        for j in range(n):
            k = j
            if j == 0:
                k = first
            elif j == first:
                k = 0
            g = table[c, k]
            R = wp.transpose(rot[g])
            x, y = R * (a - pos[g]), R * (b - pos[g])
            pad = 1.0e-5 * (1.0 + wp.length(x) + wp.length(y) + wp.length(half[g]))
            if j == 0 or _segment_bound(x, y, center[g], half[g]) <= distance + pad:
                if wp.static(hulls):
                    value, t = _hull_segment(meshes[g], size[g], x, y)
                else:
                    value, t = _primitive_segment(a, b, pos[g], rot[g], size[g], kind[g])
                if j == 0 or value < distance or (value == distance and k < slot):
                    distance = value
                    param = t
                    slot = k
        if n < table.shape[1] and distance > _PAD:
            distance = _PAD
            param = 0.5
            slot = n
        d_out[i] = distance
        t_out[i] = param
        geom[i] = table[c, slot]

    return _closest_segment


_closest_hull = _make_closest_segment(True)
_closest_primitive = _make_closest_segment(False)


@wp.kernel
def _seg_pair_kernel(
    A: wp.array(dtype=wp.vec3),
    B: wp.array(dtype=wp.vec3),
    cell: wp.array(dtype=wp.int32),
    count: wp.array(dtype=wp.int32),
    table: wp.array2d(dtype=wp.int32),
    pos: wp.array(dtype=wp.vec3),
    rot: wp.array(dtype=wp.mat33),
    size: wp.array(dtype=wp.vec3),
    kind: wp.array(dtype=wp.int32),
    meshes: wp.array(dtype=wp.uint64),
    d_out: wp.array2d(dtype=float),
    t_out: wp.array2d(dtype=float),
):
    """Thread (i, k): minimum over t in [0, 1] of the SDF of the k-th geom of the cell of segment i along the segment (golden-section search, as the torch reference)."""
    i, k = wp.tid()
    c = cell[i]
    if k >= count[c]:  # pad slot
        d_out[i, k] = _PAD
        t_out[i, k] = 0.5
        return
    g = table[c, k]
    a = A[i]
    b = B[i]
    p = pos[g]
    R = rot[g]
    sz = size[g]
    kd = kind[g]
    if kd == 7:
        distance, param = _hull_segment(meshes[g], sz, wp.transpose(R) * (a - p), wp.transpose(R) * (b - p))
        d_out[i, k] = distance
        t_out[i, k] = param
        return
    d, t = _primitive_segment(a, b, p, R, sz, kd)
    d_out[i, k] = d
    t_out[i, k] = t


@wp.kernel
def _normal_kernel(
    A: wp.array(dtype=wp.vec3),
    B: wp.array(dtype=wp.vec3),
    t: wp.array(dtype=float),
    geom: wp.array(dtype=wp.int32),
    pos: wp.array(dtype=wp.vec3),
    rot: wp.array(dtype=wp.mat33),
    size: wp.array(dtype=wp.vec3),
    kind: wp.array(dtype=wp.int32),
    meshes: wp.array(dtype=wp.uint64),
    x_out: wp.array(dtype=wp.vec3),
    n_out: wp.array(dtype=wp.vec3),
):
    """Minimizer x* = A + t* (B - A) and the unit normal (SDF gradient, world frame) there of the chosen geom."""
    i = wp.tid()
    x = A[i] + t[i] * (B[i] - A[i])
    g = geom[i]
    R = rot[g]
    x_out[i] = x
    if kind[g] == 7:
        _d, normal = _hull_distance(meshes[g], size[g], wp.transpose(R) * (x - pos[g]))
        n_out[i] = R * normal
        return
    n_out[i] = R * _sdf_grad_local(wp.transpose(R) * (x - pos[g]), size[g], kind[g])


def _collision_hull(model: mujoco.MjModel, asset: int, device: str) -> tuple[wp.Mesh, np.ndarray]:
    """Use MuJoCo's convex support vertices, including any maxhullvert reduction."""
    from scipy.spatial import ConvexHull

    start, count = int(model.mesh_vertadr[asset]), int(model.mesh_vertnum[asset])
    vertices = model.mesh_vert[start : start + count]
    graph = int(model.mesh_graphadr[asset])
    if graph >= 0:
        n = int(model.mesh_graph[graph])
        vertices = vertices[model.mesh_graph[graph + 2 + n : graph + 2 + 2 * n]]
    hull = ConvexHull(vertices)
    faces = hull.simplices.copy()
    a, b, c = hull.points[faces].transpose(1, 0, 2)
    reverse = np.einsum("ij,ij->i", np.cross(b - a, c - a), hull.equations[:, :3]) < 0
    faces[reverse] = faces[reverse, ::-1]
    mesh = wp.Mesh(
        points=wp.array(vertices, dtype=wp.vec3, device=device),
        indices=wp.array(faces.ravel(), dtype=wp.int32, device=device),
    )
    return mesh, vertices.mean(axis=0)


class TerrainGrid:
    """Terrain primitives and convex hulls of a compiled model, bucketed in a uniform xy grid."""

    def __init__(self, model: mujoco.MjModel, device: str, reach: float, body: str = "terrain"):
        data = mujoco.MjData(model)
        mujoco.mj_kinematics(model, data)
        bid = model.body(body).id
        ids = [g for g in np.nonzero(model.geom_bodyid == bid)[0] if model.geom_contype[g] or model.geom_conaffinity[g]]
        bad = sorted({mujoco.mjtGeom(model.geom_type[g]).name for g in ids if int(model.geom_type[g]) not in _KINDS})
        if bad:
            raise NotImplementedError(f"the terrain SDF supports box / cylinder / capsule / sphere / plane / convex mesh terrain geoms, found {bad}")
        G = len(ids)
        pos = data.geom_xpos[ids].copy()
        rot = data.geom_xmat[ids].reshape(G, 3, 3).copy()
        size = model.geom_size[ids].copy()
        kind = np.array([_KINDS[int(model.geom_type[g])] for g in ids])
        # Keep BVHs alive for the lifetime of captured kernels and share repeated assets.
        self._hulls = {}
        mesh_ids = np.zeros(G + 1, dtype=np.uint64)
        self.cell_size = 0.25 if MESH in kind else CELL
        # world-axis half extents (xy bounding box) of every geom
        half = np.zeros((G, 2))
        for i in range(G):
            if kind[i] == MESH:
                asset = int(model.geom_dataid[ids[i]])
                if asset not in self._hulls:
                    self._hulls[asset] = _collision_hull(model, asset, device)
                # Mesh dimensions are in the BVH. Use the shape parameter
                # vector for an interior point in the compiled mesh frame.
                mesh, size[i] = self._hulls[asset]
                mesh_ids[i] = mesh.id
                bounds = model.geom_aabb[ids[i]]
                half[i] = np.abs(rot[i, :2] @ bounds[:3]) + np.abs(rot[i, :2]) @ bounds[3:]
            elif kind[i] == BOX:
                half[i] = np.abs(rot[i, :2, :]) @ size[i]
            elif kind[i] == CYLINDER:  # axis z: radius disc + half height along the axis
                half[i] = np.abs(rot[i, :2, 2]) * size[i, 1] + size[i, 0] * np.sqrt(np.clip(1 - rot[i, :2, 2] ** 2, 0, 1))
            elif kind[i] == CAPSULE:
                half[i] = np.abs(rot[i, :2, 2]) * size[i, 1] + size[i, 0]
            elif kind[i] == SPHERE:
                half[i] = size[i, 0]
            else:
                half[i] = np.inf
        self.num_geoms = G
        self.kinds = tuple(sorted({int(k) for k in kind}))
        planes = np.nonzero(kind == PLANE)[0]
        finite = np.nonzero(kind != PLANE)[0]
        lo, hi = (pos[finite, :2] - half[finite] - reach), (pos[finite, :2] + half[finite] + reach)
        if len(finite):
            self.x0, self.y0 = float(lo[:, 0].min()), float(lo[:, 1].min())
            self.nx, self.ny = int(np.ceil((hi[:, 0].max() - self.x0) / self.cell_size)), int(np.ceil((hi[:, 1].max() - self.y0) / self.cell_size))
        else:
            self.x0 = self.y0 = 0.0
            self.nx = self.ny = 0
        cells: dict[int, list[int]] = {}
        for j, i in enumerate(finite):
            ix0, ix1 = int((lo[j, 0] - self.x0) // self.cell_size), int((hi[j, 0] - self.x0) // self.cell_size)
            iy0, iy1 = int((lo[j, 1] - self.y0) // self.cell_size), int((hi[j, 1] - self.y0) // self.cell_size)
            for ix in range(ix0, min(ix1, self.nx - 1) + 1):
                for iy in range(iy0, min(iy1, self.ny - 1) + 1):
                    cells.setdefault(1 + ix * self.ny + iy, []).append(int(i))
        self.K = max([len(v) for v in cells.values()], default=0) + len(planes)
        table = np.full((1 + self.nx * self.ny, max(self.K, 1)), G, dtype=np.int64)  # row 0: outside the grid; G: the pad geom
        for c, v in cells.items():
            table[c, : len(v) + len(planes)] = v + list(planes)
        if len(planes):
            table[table[:, 0] == G, : len(planes)] = planes
        self.table = torch.as_tensor(table, device=device)
        self.count = (self.table < G).sum(1)  # geoms per cell (the rows are filled from the front)
        # parameters with the pad geom appended
        f = lambda a, fill: torch.as_tensor(np.concatenate([a, fill], 0), dtype=torch.float32, device=device)
        self.pos, self.rot, self.size = f(pos, np.zeros((1, 3))), f(rot, np.eye(3)[None]), f(size, np.ones((1, 3)))
        self.kind = torch.as_tensor(np.concatenate([kind, [PAD_KIND]]), dtype=torch.int64, device=device)
        self._upload(mesh_ids)
        if self.K > 1 and (self.kinds == (MESH,) or (MESH not in self.kinds and PLANE not in self.kinds)):
            device_wp = wp.device_from_torch(self.pos.device)
            bounds = model.geom_aabb[ids]
            self._local_bounds = tuple(
                wp.array(np.ascontiguousarray(x, np.float32), dtype=wp.vec3, device=device_wp)
                for x in (bounds[:, :3], bounds[:, 3:])
            )

    def _upload(self, mesh_ids: np.ndarray | None = None):
        """Warp views (zero-copy) of the tensors, with int32 indices; the torch tensors are kept as attributes so that the memory stays alive."""
        self._local_bounds = None
        if mesh_ids is None:
            mesh_ids = np.zeros(self.num_geoms + 1, dtype=np.uint64)
        self._meshes = wp.array(mesh_ids, dtype=wp.uint64, device=wp.device_from_torch(self.pos.device))
        self._table32, self._count32, self._kind32 = self.table.int().contiguous(), self.count.int().contiguous(), self.kind.int().contiguous()
        self._pos, self._rot, self._size = self.pos.contiguous(), self.rot.contiguous(), self.size.contiguous()
        self._wp = (
            wp.from_torch(self._count32, dtype=wp.int32),
            wp.from_torch(self._table32, dtype=wp.int32),
            wp.from_torch(self._pos, dtype=wp.vec3),
            wp.from_torch(self._rot, dtype=wp.mat33),
            wp.from_torch(self._size, dtype=wp.vec3),
            wp.from_torch(self._kind32, dtype=wp.int32),
        )

    def cells(self, xy: torch.Tensor) -> torch.Tensor:
        """Cell row of every xy (B, 2) (0: outside the grid)."""
        ix = torch.floor((xy[:, 0] - self.x0) / self.cell_size).long()
        iy = torch.floor((xy[:, 1] - self.y0) / self.cell_size).long()
        inside = (ix >= 0) & (ix < self.nx) & (iy >= 0) & (iy < self.ny)
        return torch.where(inside, 1 + ix * self.ny + iy, torch.zeros_like(ix))

    def gather(self, cell: torch.Tensor, k: int):
        """Geom parameters (pos, rot, size, kind) of the first ``k`` geoms of the given cells: (B, k, ...)."""
        idx = self.table[cell, :k]
        return self.pos[idx], self.rot[idx], self.size[idx], self.kind[idx]


@torch.compiler.disable  # a clean graph break: dynamo never traces into Warp
def _seg_min(A: torch.Tensor, Bq: torch.Tensor, grid: TerrainGrid, cell: torch.Tensor, need_normal: bool):
    """Exact distance of the segments A-B (N, 3) to the min over the geoms of their cell (``grid.table[cell]``): per geom the minimum over t in [0, 1] of the (convex) signed distance of the
    primitive along the segment, found by golden-section search (24 iterations: the segment is located to 1e-5 of its length, i.e. a few micrometres), then the min over the geoms.
    Returns d (N,), (with ``need_normal``) the minimizing point x* (N, 3), the parameter t* (N,), and (with ``need_normal``) the unit normal there (N, 3), the gradient of d w.r.t. x*
    (0 where the nearest slot is a pad); without ``need_normal`` x* and the normal are None."""
    N, K = A.shape[0], grid.table.shape[1]
    A, Bq, cell32 = A.detach().contiguous(), Bq.detach().contiguous(), cell.int().contiguous()
    device = wp.device_from_torch(A.device)
    stream = wp.stream_from_torch(torch.cuda.current_stream(A.device))
    count, table, pos, rot, size, kind = grid._wp
    wA, wB, wc = wp.from_torch(A, dtype=wp.vec3), wp.from_torch(Bq, dtype=wp.vec3), wp.from_torch(cell32, dtype=wp.int32)
    if grid._local_bounds is not None:
        d, t, geom = A.new_empty(N), A.new_empty(N), cell32.new_empty(N)
        wp.launch(
            _closest_hull if grid.kinds == (MESH,) else _closest_primitive, dim=N, device=device, stream=stream,
            inputs=[wA, wB, wc, count, table, pos, rot, size, kind, grid._meshes, *grid._local_bounds,
                    wp.from_torch(d), wp.from_torch(t), wp.from_torch(geom, dtype=wp.int32)],
        )
    else:
        d_pair, t_pair = A.new_empty(N, K), A.new_empty(N, K)
        wp.launch(_seg_pair_kernel, dim=(N, K), inputs=[wA, wB, wc, count, table, pos, rot, size, kind, grid._meshes, wp.from_torch(d_pair), wp.from_torch(t_pair)], device=device, stream=stream)
        d, j = d_pair.min(1)
        t = t_pair.gather(1, j[:, None]).squeeze(1)
        if need_normal:
            geom = grid._table32[cell, j].contiguous()
    if not need_normal:
        return d, None, t, None
    x, g = A.new_empty(N, 3), A.new_empty(N, 3)
    wp.launch(_normal_kernel, dim=N, inputs=[wA, wB, wp.from_torch(t), wp.from_torch(geom, dtype=wp.int32), pos, rot, size, kind, grid._meshes, wp.from_torch(x, dtype=wp.vec3), wp.from_torch(g, dtype=wp.vec3)], device=device, stream=stream)
    return d, x, t, g


class _SegMinSdf(torch.autograd.Function):
    """d = min over the geoms and over the segment of the SDF; the gradient w.r.t. the end points is the unit normal at the minimizer (envelope theorem: x* = A + t* (B - A), t* fixed)."""

    @staticmethod
    def forward(ctx, A, Bq, grid, cell):
        need = ctx.needs_input_grad[0] or ctx.needs_input_grad[1]
        d, _, t, g = _seg_min(A, Bq, grid, cell, need)
        if need:
            ctx.save_for_backward(g, t)
        return d

    @staticmethod
    def backward(ctx, grad_out):
        g, t = ctx.saved_tensors
        gg = grad_out.unsqueeze(-1) * g
        return gg * (1 - t).unsqueeze(-1), gg * t.unsqueeze(-1), None, None


@torch.compiler.disable
def _seg_min_diff(A: torch.Tensor, Bq: torch.Tensor, grid: TerrainGrid, cell: torch.Tensor) -> torch.Tensor:
    return _SegMinSdf.apply(A, Bq, grid, cell)


class SdfContact:
    """Exact capsule-SDF distance of the configured links against the primitive terrain of a compiled model (used for ``contact_violation``)."""

    def __init__(
        self,
        terrain_model: mujoco.MjModel,
        device: str,
        segments: dict | None = None,
        simplified: bool = True,
        links: tuple[str, ...] = VIOLATION_LINKS,
        margin: float = 0.05,
    ):
        segments = segments if segments is not None else body_spheres.segments(simplified, links=links)
        t = lambda a: torch.as_tensor(np.asarray(a), dtype=torch.float32, device=device)
        self.seg_a = torch.cat([t(segments[k][0]) for k in links])  # (S, 3), link frame
        self.seg_b = torch.cat([t(segments[k][1]) for k in links])
        self.radii = torch.cat([t(segments[k][2]) for k in links])
        sizes = [len(segments[k][2]) for k in links]
        reach = max(float(torch.maximum(self.seg_a.norm(dim=-1), self.seg_b.norm(dim=-1)).max() + self.radii.max()), 0.0) + margin
        self.grid = TerrainGrid(terrain_model, device, reach)
        self.owner = torch.repeat_interleave(torch.arange(len(sizes), device=device), torch.tensor(sizes, device=device))
        ends = np.cumsum([0] + sizes)
        self.bounds = [(int(ends[i]), int(ends[i + 1])) for i in range(len(sizes))]
        self.device = device

    def distance(self, bp: torch.Tensor, bR: torch.Tensor, with_point: bool = False):
        """d_b (B, L) for the link poses bp (B, L, 3), bR (B, L, 3, 3) in the world frame; differentiable w.r.t. both. ``with_point``: also the closest terrain point
        of the nearest capsule (B, L, 3) (no gradient). All capsules of all bodies are evaluated as one flat batch, each against the geoms of the cell of its body."""
        B = bp.shape[0]
        owner = self.owner
        A = bp[:, owner] + torch.einsum("bsij,sj->bsi", bR[:, owner], self.seg_a)  # (B, S, 3)
        Bq = bp[:, owner] + torch.einsum("bsij,sj->bsi", bR[:, owner], self.seg_b)
        cell = self.grid.cells(bp[:, :, :2].detach().reshape(-1, 2)).view(B, -1)[:, owner]  # (B, S)
        sd, g, xs = self._seg_min_points(A.reshape(-1, 3), Bq.reshape(-1, 3), cell.reshape(-1), with_point)
        sd = sd.view(B, -1)
        v = sd - self.radii
        ds, pts = [], []
        for a, b in self.bounds:
            vb = v[:, a:b]
            if with_point:
                j = vb.argmin(-1, keepdim=True)
                ds.append(vb.gather(1, j).squeeze(1))
                j3 = j.unsqueeze(-1).expand(-1, 1, 3)
                xj, gj = xs.view(B, -1, 3)[:, a:b].gather(1, j3).squeeze(1), g.view(B, -1, 3)[:, a:b].gather(1, j3).squeeze(1)
                sj = sd[:, a:b].gather(1, j).squeeze(1)
                pts.append((xj - sj.unsqueeze(-1) * gj).detach())
            else:
                ds.append(vb.min(-1).values)
        d = torch.stack(ds, 1)
        return (d, torch.stack(pts, 1)) if with_point else d

    def _seg_min_points(self, A: torch.Tensor, Bq: torch.Tensor, cell: torch.Tensor, with_point: bool):
        """min over the geoms of the cell of every segment (N rows) of the SDF along the segment -> (N,) (with ``with_point`` also the normal and the minimizing point (N, 3), no gradient)."""
        if with_point:
            d, x, _, g = _seg_min(A, Bq, self.grid, cell, True)
            return d, g, x
        return _seg_min_diff(A, Bq, self.grid, cell), None, None


def get_violation_sdf(env) -> SdfContact:
    """The exact terrain distance of the bodies that must never touch the terrain (``VIOLATION_LINKS``: the torso, which carries the head), built once per env:
    the reference clearance filter and imagination mirror of the ``contact_violation`` termination."""
    env = env.unwrapped
    if getattr(env, "_acp_violation_sdf", None) is None:
        env._acp_violation_sdf = SdfContact(
            env.sim.mj_model,
            str(env.device),
            simplified=bool(getattr(env.cfg, "simplified_collision", False)),
            links=VIOLATION_LINKS,
        )
    return env._acp_violation_sdf
