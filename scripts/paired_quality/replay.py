"""Replay saved dual Piper motion with the fixed Ego2Robot processor rules."""

import ast
import copy
import hashlib
import json
import pathlib
import re
from pathlib import Path
from types import SimpleNamespace
from typing import Optional
import xml.etree.ElementTree as ET

import h5py
import mujoco
import numpy as np
from scipy.spatial.transform import Rotation


COMMIT = "244a4ee02f02b2e93e94a81f27963597e0815ce6"
SIDES = ("left", "right")
SOURCE_HASHES = {
    "ego2robot/processors/robot_inpaint/processor.py": "c67b6d2ec190230e4797a143fd6ab55eac564f87285e1c818abaf8a6c28ba829",
    "ego2robot/processors/robot_inpaint/mujoco_bimanual.py": "ec27de5a1b69ba2ebad1ecc2e68767abab0c75dabef7d5acac3f125ec340cb84",
    "scripts/convert_to_lerobot.py": "13a24058e4024811484e8b4c67f5ba77f11446a89dcf8af9cd98b7c35e1b7ae1",
}


def matrices(position, quaternion):
    pose = np.broadcast_to(np.eye(4), (len(position), 4, 4)).copy()
    pose[:, :3, :3] = Rotation.from_quat(quaternion).as_matrix()
    pose[:, :3, 3] = position
    return pose


def arm_field(data, key):
    return np.stack([data[f"{key}_{side}"] for side in SIDES], axis=1)


def episode_pass(valid):
    return bool(5 * np.count_nonzero(~valid) < 3 * len(valid))


def load_reference_hands(ep, indices):
    hands, present = [], []
    for side in SIDES:
        with np.load(ep / "action_processor" / f"actions_{side}_shoulders.npz") as act, \
             np.load(ep / "hand_processor" / f"hand_data_{side}.npz") as hand, \
             np.load(ep / "smoothing_processor" / f"smoothed_actions_{side}_shoulders.npz") as smooth:
            frame_map = act["union_indices"]
            if not np.array_equal(frame_map, indices):
                raise ValueError(f"{side} action source frame map differs from saved product")
            detected = hand["hand_detected"][frame_map].astype(bool)
            valid_hand = detected & act["hand_valid_world"] if "hand_valid_world" in act else detected
            hands.append(valid_hand)
            present.append(np.any(np.abs(smooth["ee_pts"]) > 1e-5) and valid_hand.sum() >= 3)
    return np.column_stack(hands), np.asarray(present, dtype=bool)


class OfficialReplay:
    def __init__(self, checkout, asset_manifest):
        for path, expected in SOURCE_HASHES.items():
            if hashlib.sha256((checkout / path).read_bytes()).hexdigest() != expected:
                raise ValueError(f"Ego2Robot source differs from {COMMIT}: {path}")
        robot = "ego2robot/robot/xml/agilex_piper"
        verified = set()
        for line in asset_manifest.read_text(encoding="utf-8").splitlines():
            digest, name = line.split(maxsplit=1)
            name = name.removeprefix("code/baseline/")
            if not name.startswith(robot + "/"):
                continue
            asset = checkout / name
            if not asset.resolve().is_relative_to((checkout / robot).resolve()):
                raise ValueError(f"Asset manifest path escapes Piper assets: {name}")
            if hashlib.sha256(asset.read_bytes()).hexdigest() != digest:
                raise ValueError(f"Piper asset hash differs: {name}")
            verified.add(asset.resolve())
        assets = {p.resolve() for p in (checkout / robot).rglob("*") if p.is_file()}
        if not assets or assets - verified:
            raise ValueError("Asset manifest must cover the complete official Piper model")

        processor_path, robot_path, _ = (checkout / p for p in SOURCE_HASHES)
        processor = ast.parse(processor_path.read_text(encoding="utf-8"))
        processor_class = next(n for n in processor.body if isinstance(n, ast.ClassDef)
                               and any(isinstance(a, ast.Assign) and any(
                                   isinstance(t, ast.Name) and t.id == "TRACKING_ERROR_THRESHOLD"
                                   for t in a.targets) for a in n.body))
        fields = {"TRACKING_ERROR_THRESHOLD", "BIMANUAL_OVERLAP_THRESHOLD", "ROBOT_COVERAGE_THRESHOLD"}
        self.thresholds = {a.targets[0].id: ast.literal_eval(a.value) for a in processor_class.body
                           if isinstance(a, ast.Assign) and isinstance(a.targets[0], ast.Name)
                           and a.targets[0].id in fields}
        process = next(n for n in processor_class.body
                       if isinstance(n, ast.FunctionDef) and n.name == "_process_frames")
        # Execute the exact final stabilization statements, with saved signals as input.
        start = next(i for i, n in enumerate(process.body)
                     if isinstance(n, ast.Assign) and ast.unparse(n.targets[0]) == "fps"
                     and i + 2 < len(process.body) and isinstance(process.body[i + 2], ast.FunctionDef)
                     and process.body[i + 2].name == "_erode_invalid")
        end = next(i for i, n in enumerate(process.body[start:], start)
                   if isinstance(n, ast.Expr) and ast.unparse(n.value) == "sequence._invalidate_cache()")
        self.stabilize = compile(ast.Module(process.body[start:end + 1], []), str(processor_path), "exec")

        tree = ast.parse(robot_path.read_text(encoding="utf-8"))
        bimanual = next(n for n in tree.body if isinstance(n, ast.ClassDef)
                        and n.name == "MujocoTwinBimanualRobot")
        helpers = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name != "_ensure_gl_context"]
        helpers += [n for n in tree.body if isinstance(n, ast.Assign) and
                    any(isinstance(t, ast.Name) and t.id == "_NAME_ATTRS" for t in n.targets)]
        helpers += [n for n in bimanual.body if isinstance(n, ast.FunctionDef)
                    and n.name in {"detect_cross_contacts", "_apply_intrinsics"}]
        self.renderer = dict(np=np, mujoco=mujoco, ET=ET, copy=copy, re=re, Path=Path, pathlib=pathlib,
                             Optional=Optional, MujocoCameraParams=SimpleNamespace,
                             XML_PATH={"Piper": checkout / robot / "scene.xml"})
        exec(compile(ast.Module(helpers, []), str(robot_path), "exec"), self.renderer)

    def valid(self, errors, hands, contacts, coverage, fps, present):
        if not np.isfinite(errors).all() or not np.isfinite(coverage).all() or not np.isfinite(contacts).all():
            raise ValueError("Non-finite L1 measurements")
        limit = self.thresholds["TRACKING_ERROR_THRESHOLD"]
        frames = [SimpleNamespace(valid_left=bool(l <= limit), valid_right=bool(r <= limit),
                                  tracking_error_left=l, tracking_error_right=r, overlap_ratio=c, coverage=p)
                  for (l, r), c, p in zip(errors, contacts, coverage, strict=True)]
        processor = SimpleNamespace(current_fps=fps, _has_left=bool(present[0]),
                                    _has_right=bool(present[1]), **self.thresholds)
        seq = SimpleNamespace(frames=frames, _invalidate_cache=lambda: None)
        exec(self.stabilize, dict(np=np, self=processor, sequence=seq,
                                  data={"hand_valid_left": hands[:, 0], "hand_valid_right": hands[:, 1]}))
        return np.array([f.valid for f in frames], dtype=bool)

    def measure(self, row):
        n, fps = int(row["frames"]), float(row["fps"])
        if n <= 0 or not np.isfinite(fps) or fps <= 0:
            raise ValueError("Frame count and FPS must be positive")
        if row["alignment_status"] != "aligned" or row["robot"] != "dual Piper":
            raise ValueError("Expected an aligned dual Piper pair")
        if row["baseline_commit"] != COMMIT:
            raise ValueError(f"Expected baseline products at {COMMIT}")
        for name in ("whale", "baseline"):
            if int(row[f"{name}_video_frames"]) != n or not Path(row[f"{name}_video"]).is_file():
                raise ValueError(f"Missing aligned {name} video")
        baseline_path = Path(row["baseline_trajectory"])
        ep = baseline_path.parent
        intrinsics = json.loads((ep / "cam_intrinsics.json").read_text(encoding="utf-8"))["left"]
        w, h = int(intrinsics["new_w"]), int(intrinsics["new_h"])
        if float(intrinsics["fps"]) != fps:
            raise ValueError("Manifest and baseline camera FPS differ")
        with np.load(baseline_path) as data, np.load(ep / "cam_extrinsics.npz") as cam:
            indices = data["source_frame_indices"]
            # Whale's saved trajectory is in full source order in the paired manifest.
            if not np.array_equal(indices, np.arange(n)):
                raise ValueError("Non-identity source frame map requires both sides' explicit frame indexes")
            r, t = cam["R_c2w"], cam["t_c2w"]
            if len(r) == 1:
                r, t = np.repeat(r, n, axis=0), np.repeat(t, n, axis=0)
            if r.shape != (n, 3, 3) or t.shape != (n, 3):
                raise ValueError("Camera transforms do not match source frames")
            c2w = matrices(t, Rotation.from_matrix(r).as_quat())
            target = arm_field(data, "action_pos")
            baseline_pos = arm_field(data, "actual_pos")
            native = data["valid"].astype(bool)
            native_error = arm_field(data, "tracking_error")
            native_contacts, native_coverage = data["overlap_ratio"], data["coverage"]
            baseline_bases = [matrices(data[f"base_pos_{s}"], data[f"base_ori_{s}"]) for s in SIDES]
            baseline_joints = [np.column_stack((data[f"actual_joints_{s}"], data[f"actual_gripper_{s}"]))
                               for s in SIDES]
        hands, present = load_reference_hands(ep, indices)
        evidence_mask = self.valid(native_error, hands, native_contacts, native_coverage, fps, present)

        with h5py.File(row["source_hdf5"]) as source:
            source_camera = source["transforms/camera"][:]
        if source_camera.shape != (n, 4, 4):
            raise ValueError("Unexpected source camera length")
        with Path(row["whale_bases"]).open(encoding="utf-8") as stream:
            base = json.load(stream)
        if base["base_frame"] not in ("camera", "world"):
            raise ValueError("Unknown EgoWhale base frame")
        whale_c2w = c2w if base["base_frame"] == "camera" else c2w @ np.linalg.inv(source_camera)
        whale_bases = [whale_c2w @ np.asarray(base["bases"][s]) for s in SIDES]
        with np.load(row["whale_trajectory"]) as motion:
            whale_joints = named_joints(motion)
        output = self.replay_motion(
            {"whale": (whale_joints, whale_bases), "baseline": (baseline_joints, baseline_bases)},
            intrinsics, r, t, target, hands, fps, present, native_error,
        )
        return output, dict(indices=indices, camera_rotation=r, hand_valid=hands, arm_present=present, target=target,
                            native_valid=native, native_signal_valid=evidence_mask, native_error=native_error,
                            native_fk_residual=np.linalg.norm(output["baseline"]["pos"] - baseline_pos, axis=-1),
                            native_contacts=native_contacts, native_coverage=native_coverage)

    def replay_motion(self, motions, intrinsics, r, t, target, hands, fps, present, absent_error):
        n = len(t)
        w, h = int(intrinsics["new_w"]), int(intrinsics["new_h"])
        camera = SimpleNamespace(name="zed", pos=np.zeros(3), ori_wxyz=[1, 0, 0, 0],
                                 fov=float(2 * np.degrees(np.arctan(h / (2 * intrinsics["fy"])))),
                                 resolution=(h, w), focalpixel=(intrinsics["fx"], intrinsics["fy"]),
                                 principalpixel=(w / 2 - intrinsics["cx"], intrinsics["cy"] - h / 2))
        xml = self.renderer["_build_bimanual_scene_xml"]("Piper", np.zeros(3), np.zeros(3),
                                                        camera_params=camera)
        model = mujoco.MjModel.from_xml_string(xml)
        self.renderer["_apply_intrinsics"](SimpleNamespace(model=model), model.camera("zed").id, camera)
        model.vis.global_.offwidth = max(w, model.vis.global_.offwidth)
        model.vis.global_.offheight = max(h, model.vis.global_.offheight)
        data = mujoco.MjData(model)
        prefixes = ("robot1_", "robot0_")
        mounts = [model.body(p + "mount") for p in prefixes]
        site_ids = [model.site(p + "attachment_site").id for p in prefixes]
        addresses = [[model.joint(p + f"joint{k}").qposadr[0] for k in range(1, 9)] for p in prefixes]
        geom_ids = [[g for g in range(model.ngeom) if model.body(int(model.geom_bodyid[g])).name.startswith(p)]
                    for p in prefixes]
        twin = SimpleNamespace(model=model, data=data, enable_cross_collision=True,
                               _geom_ids_0=geom_ids[1], _geom_ids_1=geom_ids[0])
        option = mujoco.MjvOption()
        option.geomgroup[:3], option.geomgroup[3:] = 1, 0
        option.sitegroup[:] = 0
        geom_type = int(mujoco.mjtObj.mjOBJ_GEOM)
        camera_quat = Rotation.from_matrix(r * [1, -1, -1]).as_quat()[:, [3, 0, 1, 2]]
        output = {}
        with mujoco.Renderer(model, height=h, width=w) as render:
            render.enable_segmentation_rendering()
            for side, (arm_joints, bases) in motions.items():
                joints = np.zeros((n, model.nq))
                for ids, values in zip(addresses, arm_joints, strict=True):
                    if values.shape != (n, 8) or not np.isfinite(values).all():
                        raise ValueError("Unexpected joint state in full source order")
                    joints[:, ids] = values
                pos, ori = np.empty((n, 2, 3)), np.empty((n, 2, 3, 3))
                contacts, coverage = np.empty(n, dtype=int), np.empty(n)
                visible = np.empty((n, 2), dtype=bool)
                quaternions = [Rotation.from_matrix(b[:, :3, :3]).as_quat()[:, [3, 0, 1, 2]] for b in bases]
                for i in range(n):
                    for m, b, q in zip(mounts, bases, quaternions):
                        m.pos[:], m.quat[:] = b[i, :3, 3], q[i]
                    model.camera("zed").pos[:], model.camera("zed").quat[:] = t[i], camera_quat[i]
                    data.qpos[:] = joints[i]
                    mujoco.mj_forward(model, data)
                    pos[i], ori[i] = data.site_xpos[site_ids], data.site_xmat[site_ids].reshape(2, 3, 3)
                    contacts[i] = self.renderer["detect_cross_contacts"](twin)
                    render.update_scene(data, camera="zed", scene_option=option)
                    seg = render.render()
                    pixels = seg[:, :, 0][seg[:, :, 1] == geom_type]
                    coverage[i] = np.count_nonzero(model.geom_bodyid[pixels]) / (w * h)
                    visible[i] = [np.isin(pixels, arm_geoms).any() for arm_geoms in geom_ids]
                errors = np.linalg.norm(pos - target, axis=-1)
                # Parked arms have an internal fallback target that is not always the
                # exported action_pos. Preserve the same recorded fallback on both sides.
                decision_errors = np.where(present, errors, absent_error)
                valid = self.valid(decision_errors, hands, contacts, coverage, fps, present)
                widths = np.column_stack([joints[:, ids[6]] - joints[:, ids[7]] for ids in addresses])
                output[side] = dict(pos=pos, ori=ori, width=widths, valid=valid, errors=errors,
                                    decision_errors=decision_errors,
                                    contacts=contacts, coverage=coverage, visible=visible)
        return output


def named_joints(motion):
    mapping = {str(name): i for i, name in enumerate(motion["joint_names"])}
    return [motion["joint_positions"][:, [mapping[f"{side}_joint{k}"] for k in range(1, 9)]]
            for side in SIDES]
