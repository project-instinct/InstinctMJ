"""Force-based contact labels, terrain witness points, and sidecar comparison."""

from __future__ import annotations

import json

import mujoco
import numpy as np
import torch
from scipy.optimize import linear_sum_assignment

from instinct_mj.rl.acp.planner import CONTACT_BODIES, CONTACT_LINKS
from instinct_mj.tasks.bm_tracking.dataset import FPS

ON_BW = 0.035
OFF_BW = 0.020
ON_FRAMES = 3
OFF_FRAMES = 3


def robot_body_weight(model):
    return float(model.body_subtreemass[model.body("pelvis").id] * np.linalg.norm(model.opt.gravity))


def sample_contacts(env):
    """One force-weighted contact sample per body at the current solved pose."""
    origins = env.scene.env_origins
    row = torch.arange(env.num_envs, device=env.device)
    bodies = []
    for body in CONTACT_BODIES:
        contact = env.scene[f"terrain_{body}"].data
        found = contact.found > 0
        force = torch.where(found[..., None], contact.force, 0)
        load = force[..., 0].clamp_min(0)
        strongest = load.argmax(dim=1)
        pos = contact.pos[row, strongest] - origins
        # The sensor returns normals from the robot toward the terrain.
        normal = -contact.normal[row, strongest]
        dist = contact.dist[row, strongest]
        frame = torch.stack((contact.normal, contact.tangent, torch.cross(contact.normal, contact.tangent, dim=-1)), dim=-1)
        net = (frame @ force.unsqueeze(-1)).squeeze(-1).sum(dim=1)
        truncated = contact.found.amax(dim=1, keepdim=True) > found.shape[1]
        bodies.append(torch.cat((
            load.sum(dim=1, keepdim=True), net.norm(dim=-1, keepdim=True),
            pos, normal, dist[:, None], found.any(dim=1, keepdim=True), truncated,
        ), dim=1))
    return torch.stack(bodies, dim=1)


def intervals(flags):
    edges = np.flatnonzero(np.diff(flags.astype(np.int8), prepend=0, append=0))
    return edges.reshape(-1, 2)


def debounce(load, weight):
    flags = np.zeros_like(load, dtype=bool)
    for b, series in enumerate(load.T):
        active = False
        run = 0
        for i, value in enumerate(series):
            limit = (OFF_BW if active else ON_BW) * weight
            switching = value < limit if active else value >= limit
            run = run + 1 if switching else 0
            flags[i, b] = active
            if run == (OFF_FRAMES if active else ON_FRAMES):
                active = not active
                flags[i - run + 1:i + 1, b] = active
                run = 0
        # A clip may end during a real contact, but a trailing part with
        # zero load and no subsequent contact has no supported point.
        if active and run:
            flags[-run:, b] = False
        for start, stop in intervals(flags[:, b]):
            if stop - start < ON_FRAMES:
                flags[start:stop, b] = False
    return flags


def closest_primitive_surface(model, data, points, normals):
    """Project terrain witnesses to the nearest exact box/cylinder/capsule surface."""
    best = np.full(len(points), np.inf)
    result = np.full_like(points, np.nan)
    terrain = model.body("terrain").id
    for gid in np.flatnonzero(model.geom_bodyid == terrain):
        center = data.geom_xpos[gid]
        rotation = data.geom_xmat[gid].reshape(3, 3)
        local = (points - center) @ rotation
        normal_local = normals @ rotation
        size = model.geom_size[gid]
        kind = model.geom_type[gid]
        if kind == mujoco.mjtGeom.mjGEOM_BOX:
            surface = np.clip(local, -size, size)
            inside = (np.abs(local) <= size).all(1)
            index = np.where(inside)[0]
            axis = np.argmin(size - np.abs(local[index]) - 1e-6 * np.abs(normal_local[index]), axis=1)
            sign = np.sign(local[index, axis])
            surface[index, axis] = np.where(sign == 0, 1, sign) * size[axis]
        else:
            radial = local[:, :2]
            radius = np.linalg.norm(radial, axis=1, keepdims=True)
            direction = radial / np.maximum(radius, 1e-12)
            direction[radius[:, 0] < 1e-12] = (1, 0)
            if kind == mujoco.mjtGeom.mjGEOM_CYLINDER:
                z = local[:, 2].clip(-size[1], size[1])
                surface = np.column_stack((direction * radius.clip(max=size[0]), z))
                inside = (radius[:, 0] <= size[0]) & (np.abs(local[:, 2]) <= size[1])
                on_side = inside & ((size[0] - radius[:, 0]) <= size[1] - np.abs(local[:, 2]))
                on_cap = inside & ~on_side
                surface[on_side, :2] = direction[on_side] * size[0]
                surface[on_cap, 2] = np.where(local[on_cap, 2] < 0, -size[1], size[1])
            elif kind == mujoco.mjtGeom.mjGEOM_CAPSULE:
                core = np.zeros_like(local)
                core[:, 2] = local[:, 2].clip(-size[1], size[1])
                delta = local - core
                delta_norm = np.linalg.norm(delta, axis=1, keepdims=True)
                delta[delta_norm[:, 0] < 1e-12] = (1, 0, 0)
                surface = core + size[0] * delta / np.linalg.norm(delta, axis=1, keepdims=True)
            else:
                raise ValueError(f"Unsupported terrain geom {gid} ({kind})")
        surface = surface @ rotation.T + center
        distance = np.linalg.norm(surface - points, axis=1)
        take = distance < best
        result[take] = surface[take]
        best[take] = distance[take]
    return result, best


def make_labels(samples, weight, model, data):
    load, force = samples[..., 0], samples[..., 1]
    point, normal = samples[..., 2:5].copy(), samples[..., 5:8].copy()
    dist, found = samples[..., 8], samples[..., 9].astype(bool)
    found &= np.isfinite(samples).all(axis=-1)
    point[~found] = np.nan
    normal[~found] = np.nan
    flags = debounce(np.where(found, load, 0), weight)
    # MuJoCo reports the midpoint between the two collision witnesses. Undo the
    # half-gap along the normal and project the terrain witness to the primitive.
    witness = point - 0.5 * dist[..., None] * normal
    projected = np.full_like(point, np.nan)
    observed = flags & found
    projected[observed], shift = closest_primitive_surface(model, data, witness[observed], normal[observed])
    label_normal = normal.copy()
    held = flags & ~found
    for b, series in enumerate(flags.T):
        for start, stop in intervals(series):
            valid = np.flatnonzero(found[start:stop, b]) + start
            for i in np.flatnonzero(held[start:stop, b]) + start:
                nearest = valid[np.argmin(np.abs(valid - i))]
                projected[i, b] = projected[nearest, b]
                label_normal[i, b] = label_normal[nearest, b]
    label_normal[~flags] = np.nan
    return dict(
        framerate=np.asarray(FPS),
        body_names=np.asarray(CONTACT_BODIES), link_names=np.asarray(CONTACT_LINKS),
        contact_flag=flags.astype(np.uint8), contact_pos_w=projected,
        contact_normal_w=label_normal, normal_force_N=load, contact_force_norm_N=force,
        sim_contact_point_w=point, sim_contact_normal_w=normal,
        sim_contact_found=found, sim_contact_dist_m=np.where(found, dist, np.nan),
        contact_point_held=held, body_weight_N=np.asarray(weight),
        params=np.asarray(json.dumps(dict(
            source="BeyondMimic / MuJoCo Warp", simplified_collision=False, self_collision=True,
            on_bw=ON_BW, off_bw=OFF_BW, on_frames=ON_FRAMES, off_frames=OFF_FRAMES,
        ))),
    ), float(shift.max(initial=0))


def compare_body(sim, previous):
    both = np.count_nonzero(sim & previous)
    missed = np.count_nonzero(~sim & previous)
    extra = np.count_nonzero(sim & ~previous)
    union = both + missed + extra
    a, b = intervals(previous), intervals(sim)
    overlap = np.maximum(0, np.minimum(a[:, None, 1], b[None, :, 1]) - np.maximum(a[:, None, 0], b[None, :, 0]))
    i, j = linear_sum_assignment(overlap, maximize=True)
    paired = [(a[x], b[y]) for x, y in zip(i, j, strict=True) if overlap[x, y]]
    onset = [int(y[0] - x[0]) for x, y in paired if x[0] and y[0]]
    offset = [int(y[1] - x[1]) for x, y in paired if max(x[1], y[1]) < len(sim)]
    timing = [
        {"reference_onset_frame": int(x[0]), "sim_onset_frame": int(y[0]),
         "reference_offset_frame_exclusive": int(x[1]), "sim_offset_frame_exclusive": int(y[1])}
        for x, y in paired
    ]
    return dict(
        iou=both / union if union else None,
        sim_frames=both + extra, reference_frames=both + missed, missed_frames=missed, extra_frames=extra,
        sim_segments=len(b), reference_segments=len(a), missed_segments=len(a) - len(paired),
        extra_segments=len(b) - len(paired), onset_delta_frames=json.dumps(onset),
        offset_delta_frames=json.dumps(offset), matched_segments=json.dumps(timing),
        mean_abs_onset_ms=float(np.abs(onset).mean() * 1000 / FPS) if onset else None,
        mean_abs_offset_ms=float(np.abs(offset).mean() * 1000 / FPS) if offset else None,
    )
