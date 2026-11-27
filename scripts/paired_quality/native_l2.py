"""Apply frozen morphology-specific L2 thresholds to native Ego2Robot trajectories."""

import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from replay import COMMIT, arm_field, episode_pass
from run import signals


def load_signals(path, camera_dir, robot, frames, fps):
    intrinsics = json.loads((camera_dir / "cam_intrinsics.json").read_text(encoding="utf-8"))
    if float(intrinsics["left"]["fps"]) != fps:
        raise ValueError(f"Camera FPS mismatch: {path}")
    source_order = np.arange(frames)
    with np.load(camera_dir / "cam_extrinsics.npz", allow_pickle=False) as saved:
        rotation = saved["R_c2w"]
        if len(rotation) == 1:
            rotation = np.repeat(rotation, frames, axis=0)
        elif "frame_indices" in saved and not np.array_equal(saved["frame_indices"], source_order):
            raise ValueError(f"Camera source timeline mismatch: {path}")
    with np.load(path, allow_pickle=False) as saved:
        valid = saved["valid"]
        indices = saved["source_frame_indices" if "source_frame_indices" in saved else "frame_indices"]
        if valid.dtype != bool or valid.shape != (frames,) or not np.array_equal(indices, source_order):
            raise ValueError(f"Unexpected mask or source timeline: {path}")
        pos = arm_field(saved, "actual_pos")
        quat = np.where(valid[:, None, None], arm_field(saved, "actual_orixyzw"), [0.0, 0.0, 0.0, 1.0])
        matrices = Rotation.from_quat(quat.reshape(-1, 4)).as_matrix().reshape(frames, 2, 3, 3)
        if robot == "Piper":
            joints = arm_field(saved, "actual_gripper")
            if joints.shape != (frames, 2, 2):
                raise ValueError(f"Unexpected Piper gripper shape: {path}")
            width = joints[..., 0] - joints[..., 1]
        else:
            width = arm_field(saved, "gripper_width").reshape(frames, 2)
    windows = list(signals(pos, matrices, width, rotation, valid, indices, rate_scale=fps / 18.0))
    return valid, indices, windows


def classify(valid, windows, limits):
    flags = {}
    scored = np.zeros_like(valid)
    for name, end, values in windows:
        outlier = values > limits[name]["high"]
        if name == "action_0":
            outlier |= values < limits[name]["low"]
        flag = np.zeros_like(valid)
        flag[end] = outlier.any(axis=1)
        flags[name] = flag
        scored[end] = True
    added = np.logical_or.reduce(list(flags.values()))
    return scored, added, flags


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--thresholds", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    with args.manifest.open(encoding="utf-8-sig", newline="") as file:
        rows = list(csv.DictReader(file))
    keys = [(r["dataset"], int(r["episode_id"])) for r in rows]
    if not keys or len(keys) != len(set(keys)):
        parser.error("The manifest must identify unique (dataset, episode_id) pairs")
    for dataset, episode_id in keys:
        if not dataset or Path(dataset).name != dataset or dataset in {".", ".."} or episode_id < 0:
            parser.error(f"Invalid dataset or episode_id: {dataset}, {episode_id}")
    threshold_bytes = args.thresholds.read_bytes()
    thresholds = json.loads(threshold_bytes)
    args.output.mkdir(parents=True, exist_ok=False)
    protocol = {"commit": COMMIT, "thresholds_sha256": hashlib.sha256(threshold_bytes).hexdigest(),
                "manifest_sha256": hashlib.sha256(args.manifest.read_bytes()).hexdigest(),
                "reference_fps": 18, "episode_reject_invalid_ratio": ">=0.60", "l3": "not run"}
    (args.output / "protocol.json").write_text(json.dumps(protocol, indent=2) + "\n", encoding="utf-8")
    results = []
    for row in rows:
        dataset = row["dataset"]
        directory = args.manifest.parent
        path = directory / row["training_npz"]
        camera_dir = directory / row["camera_dir"] if row.get("camera_dir") else path.parent
        robot, frames, fps = row["robot"], int(row["frames"]), float(row["fps"])
        if path.name != f"training_data_{robot}_shoulders.npz" or frames < 1 or not np.isfinite(fps) or fps <= 0:
            raise ValueError(f"Invalid trajectory metadata: {path}")
        l1, indices, windows = load_signals(path, camera_dir, robot, frames, fps)
        scored, added, flags = classify(l1, windows, thresholds[robot])
        valid = l1 & ~added
        evidence = Path("frames") / dataset / f"{int(row['episode_id']):03d}.npz"
        destination = args.output / evidence
        destination.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(destination, source_frame_indices=indices, l1_valid=l1, l2_scored=scored,
                            l2_added_invalid=added, l1_l2_valid=valid, **flags)
        results.append(dict(row, l1_valid_frames=int(l1.sum()), l1_pass=episode_pass(l1),
                            l2_scored_frames=int(scored.sum()), l2_status="scored" if scored.any() else "no_valid_window",
                            l2_added_invalid_frames=int(added.sum()), l1_l2_valid_frames=int(valid.sum()),
                            l1_l2_pass=episode_pass(valid), frame_evidence=evidence.as_posix(),
                            evidence_sha256=hashlib.sha256(destination.read_bytes()).hexdigest()))
    with (args.output / "episode_qc.csv").open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(results[0]))
        writer.writeheader()
        writer.writerows(results)


if __name__ == "__main__":
    main()
