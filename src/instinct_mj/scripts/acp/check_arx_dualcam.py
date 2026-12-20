"""Check five-tile ARX clip routing, passive hinges and both depth images against MuJoCo."""

import argparse

import mujoco
import numpy as np
import torch

from instinct_mj.rl.acp.arx_dualcam_acp import DEPTH_MAX, DEPTH_MIN, DualDepthCameraGPU
from instinct_mj.rl.acp.arx_dynamic_scene import (
    TILE_STATIC_BOXES,
    build_or_load_arx_dynamic_nabla,
    load_arx_dynamic_dataset,
    make_eval_mj_model,
)
from instinct_mj.rl.acp.arx_dynamic_stage2 import GenericArxEnvHelper
from instinct_mj.rl.acp.arx_gauntlet_scene import model_order


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True)
    args = parser.parse_args()
    path, meta = build_or_load_arx_dynamic_nabla(dualcam=True)
    assert meta["islands"]
    ds = load_arx_dynamic_dataset(args.dataset, meta)
    cam = DualDepthCameraGPU(meta, ds)
    helper = GenericArxEnvHelper(ds, meta)
    m = make_eval_mj_model()
    engine = mujoco.MjModel.from_xml_path(meta["xml"])
    assert engine.nv == m.nv == 54
    print(path, m.nv, "DOFs")
    for model in (m, engine):
        b = model.body("push_door").id
        assert model.body_mass[b] == 18 and model.body_geomnum[b] == 1
        assert not (model.body_parentid == b).any()
        joint = model.joint("push_door_hinge").id
        assert model.body_jntnum[b] == 1 and model.body_jntadr[b] == joint
        assert joint not in model.actuator_trnid[:, 0]
        assert model.actuator("door_latch").trnid[0] == model.joint("door_hinge").id
        assert model.body("handle").parentid[0] == model.body("door").id
    pairs = {engine.geom(g).name for g in engine.pair_geom1} | {
        engine.geom(g).name for g in engine.pair_geom2
    }
    assert {"leaf", "push_leaf", "lever_front", "lever_back"} <= pairs
    frames = []
    labels = []
    for i, name in enumerate(ds.clip_names):
        if not name.startswith(("ajar_walk_", "open_go_", "close_go_")):
            continue
        push = name.startswith("ajar_walk_")
        assert int(ds.clip_tiles[i]) == (4 if push else 3)
        assert int(ds.clip_kinds[i]) == (3 if push else 2)
        start, length = int(ds.clip_starts[i]), int(ds.clip_lengths[i])
        rows = torch.arange(start, start + length, device="cuda")
        q = ds.qpos[rows]
        hinge = meta["push_door_qadr" if push else "door_qadr"]
        assert q[:, hinge].max() - q[:, hinge].min() > 0.1
        assert not q[:, meta["door_qadr" if push else "push_door_qadr"]].any()
        obs, _ = helper.build_generic_obj_obs_and_tokens(
            q, ds.qvel[rows], ds.locked[rows], rows, noise_scale=1.0
        )
        assert (obs[:, 30] == int(not push)).all()
        torch.testing.assert_close(obs[:, 28], q[:, hinge])
        if push:
            assert (
                not ds.locked[rows].any()
                and not obs[:, 30:40].any()
                and not obs[:, -1].any()
            )
        print(
            name,
            "tile",
            int(ds.clip_tiles[i]),
            "frames",
            length,
            "locked",
            int(ds.locked[rows].sum()),
        )
        for t in (start, start + length // 3, start + length // 2):
            frames.append(t)
            labels.append(name)
    assert len(frames) == 18
    q = ds.qpos[frames]
    down, _, front, _ = cam.render_both(q)
    order, _, _ = model_order(engine, m)
    m.geom_group[:] = 5
    for name in [row[0] for tile in TILE_STATIC_BOXES.values() for row in tile] + [
        "leaf",
        "push_leaf",
        "stem",
        "lever_front",
        "lever_back",
        "wood",
        "plank",
    ]:
        m.geom_group[m.geom(name).id] = 0
    group = np.array([1, 0, 0, 0, 0, 0], np.uint8)
    d = mujoco.MjData(m)
    gid = np.zeros(1, np.int32)
    seen = set()
    errors = []
    for b, state in enumerate(q.cpu().numpy()):
        d.qpos[:] = state[order]
        mujoco.mj_forward(m, d)
        torso = d.body("torso_link")
        R = torso.xmat.reshape(3, 3)
        for which, img in (("down", down), ("fwd", front)):
            pos = torso.xpos + R @ getattr(cam, which + "_off_torso").cpu().numpy()
            dirs = getattr(cam, which + "_dirs").cpu().numpy() @ R.T
            ref = []
            for vec in dirs:
                t = mujoco.mj_ray(m, d, pos, vec, group, 1, -1, gid)
                if 0 <= t < DEPTH_MAX:
                    name = m.geom(gid[0]).name
                    if labels[b].startswith("ajar_walk"):
                        assert name == "push_leaf" or name.startswith("t4_")
                    seen.add(name)
                ref.append(DEPTH_MAX if t < 0 else t)
            errors.extend(
                np.abs(
                    img[b].flatten().cpu().numpy() * DEPTH_MAX
                    - np.clip(ref, DEPTH_MIN, DEPTH_MAX)
                )
            )
    print(
        len(errors),
        "pixels, mean/max error (m)",
        np.mean(errors),
        max(errors),
        sorted(seen),
    )
    assert {"leaf", "push_leaf", "lever_front"} <= seen
    assert np.isfinite(errors).all() and max(errors) < 1e-3


if __name__ == "__main__":
    main()
