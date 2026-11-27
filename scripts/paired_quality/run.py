"""Offline paired quality assessment, with an explicit baseline calibration set."""

import argparse
import csv
import hashlib
import json
import os
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")

import numpy as np
from scipy.spatial.transform import Rotation

from replay import COMMIT, SIDES, OfficialReplay, arm_field, episode_pass


def read_rows(path):
    with path.open(encoding="utf-8-sig", newline="") as file:
        rows = list(csv.DictReader(file))
    episodes = [r["source_episode"] for r in rows]
    if not episodes or any(not ep for ep in episodes) or len(set(episodes)) != len(episodes):
        raise ValueError(f"Manifest must identify unique source episodes: {path}")
    return rows


def signals(pos, ori, width, camera, valid, indices, rate_scale=1.0):
    """Use the exporter EEF axes and C.2 camera-relative motion between adjacent frames."""
    n = len(valid)
    if pos.shape != (n, 2, 3) or ori.shape != (n, 2, 3, 3) or width.shape != (n, 2):
        raise ValueError("Unexpected dual-arm state shape")
    if camera.shape != (n, 3, 3) or indices.shape != (n,) or n == 0:
        raise ValueError("L2 state and source timeline differ")
    if not all(np.isfinite(a[valid]).all() for a in (pos, ori, width, camera)):
        raise ValueError("Non-finite state in L1-valid frames")
    # Invalid frames never enter an L2 window. Replace them before rotations and differences.
    pos = np.where(valid[:, None, None], pos, 0.0)
    ori = np.where(valid[:, None, None, None], ori, np.eye(3))
    width = np.where(valid[:, None], width, 0.0)
    camera = np.where(valid[:, None, None], camera, np.eye(3))
    quat = Rotation.from_matrix(ori.reshape(-1, 3, 3)).as_quat().reshape(n, 2, 4)
    flips = np.sum(quat[1:] * quat[:-1], axis=-1) < 0
    quat[1:] *= np.where(np.logical_xor.accumulate(flips, axis=0), -1, 1)[..., None]
    state = np.concatenate([pos, quat, width[..., None]], axis=2).reshape(n, 16)
    cam = camera[:-1, None]
    cam_inv = cam.swapaxes(-1, -2)
    dp = (cam_inv @ (pos[1:] - pos[:-1])[..., None])[..., 0]
    dr = cam_inv @ ori[1:] @ ori[:-1].swapaxes(-1, -2) @ cam
    rotvec = (Rotation.from_matrix(dr.reshape(-1, 3, 3)).as_rotvec().reshape(n - 1, 2, 3)
              if n > 1 else np.empty((0, 2, 3)))
    action = np.concatenate([dp * rate_scale, rotvec * rate_scale, width[1:, :, None]], axis=2).reshape(n - 1, 14)
    adjacent = np.diff(indices) == 1
    for name, array, start, shift in (("state", state, 1, 0), ("action", action, 0, 1)):
        for order in range(start, 4):
            span = order + shift + 1
            if span > n:
                ends = np.empty(0, dtype=int)
            else:
                window_ok = np.lib.stride_tricks.sliding_window_view(valid, span).all(axis=1)
                window_ok &= np.lib.stride_tricks.sliding_window_view(adjacent, span - 1).all(axis=1)
                ends = np.flatnonzero(window_ok)
            values = np.diff(array, n=order, axis=0)[ends] * rate_scale ** order
            yield f"{name}_{order}", ends + span - 1, np.abs(values) if order else values


def calibrate(rows):
    pools = {}
    for row in rows:
        if row["baseline_commit"] != COMMIT:
            raise ValueError(f"Calibration requires the fixed Ego2Robot commit: {row['source_episode']}")
        path = Path(row["baseline_trajectory"])
        if path.name != "training_data_Piper_shoulders.npz":
            raise ValueError("Calibration requires Ego2Robot dual Piper trajectories")
        with np.load(path) as data, np.load(path.with_name("cam_extrinsics.npz")) as cam:
            valid = data["valid"].astype(bool)
            indices = data["source_frame_indices"]
            rotation = cam["R_c2w"]
            rotation = np.repeat(rotation, len(indices), axis=0) if len(rotation) == 1 else rotation[indices]
            grippers = arm_field(data, "actual_gripper")
            widths = grippers[..., 0] - grippers[..., 1]
            quat = np.where(valid[:, None, None], arm_field(data, "actual_orixyzw"), [0.0, 0.0, 0.0, 1.0])
            ori = Rotation.from_quat(quat.reshape(-1, 4))
            for key, _, values in signals(arm_field(data, "actual_pos"), ori.as_matrix().reshape(-1, 2, 3, 3),
                                          widths, rotation, valid, indices):
                pools.setdefault(key, []).append(values)
    thresholds = {}
    for key, chunks in pools.items():
        values = np.concatenate(chunks)
        if len(values) == 0:
            raise ValueError(f"Calibration has no valid continuous windows for {key}")
        q1, q99 = np.quantile(values, (0.01, 0.99), axis=0)
        margin = 3 * (q99 - q1)
        thresholds[key] = {"low": (q1 - margin).tolist(), "high": (q99 + margin).tolist(),
                           "sample_count": len(values)}
    return thresholds


def score_l2(measured, evidence, thresholds, rate_scale=1.0):
    ori = measured["ori"]
    # Invert the site's gripper axes exactly as the exporter does.
    raw = ori[..., [2, 0, 1]] * [1, -1, -1]
    valid = measured["valid"]
    flags = {}
    scored = np.zeros_like(valid)
    for key, idx, values in signals(measured["pos"], raw, measured["width"], evidence["camera_rotation"],
                                    valid, evidence["indices"], rate_scale):
        limits = thresholds[key]
        outlier = values > limits["high"]
        if key == "action_0":
            outlier |= values < limits["low"]
        flag = np.zeros_like(valid)
        flag[idx] = outlier.any(axis=1)
        scored[idx] = True
        flags[key] = flag
    added = np.logical_or.reduce(list(flags.values()))
    return {"valid": valid & ~added, "added": added, "scored": scored, **flags}


def report_l3(args, episodes):
    if args.l3_results is None:
        return {}
    if not args.l3_model:
        raise ValueError("An L3 result import requires the model names explicitly approved for this run")
    results = {}
    for row in read_rows(args.l3_results):
        ep = row["source_episode"]
        if ep not in episodes or row["model"] not in args.l3_model:
            raise ValueError(f"L3 episode or model is outside this run: {ep}, {row['model']}")
        if any(row[key] not in {"pass", "reject", "pending"} for key in ("whale", "baseline")):
            raise ValueError(f"Unexpected L3 verdict: {ep}")
        results[ep] = row
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True, help="Aligned dual-Piper paired_manifest.csv")
    parser.add_argument("--baseline-code", type=Path, required=True, help="Frozen Ego2Robot source tree")
    parser.add_argument("--piper-assets", type=Path, required=True, help="Frozen Piper asset SHA-256 list")
    parser.add_argument("--calibration", type=Path, help="Separate Ego2Robot CSV for L2 thresholds")
    parser.add_argument("--output", type=Path, required=True, help="New, independent output directory")
    parser.add_argument("--l3-results", type=Path, help="Optional offline import of paired L3 verdicts")
    parser.add_argument("--l3-model", action="append", help="User-approved model in L3 import; repeatable")
    args = parser.parse_args()
    rows = read_rows(args.manifest)
    episodes = {r["source_episode"] for r in rows}
    if args.calibration:
        calibration = read_rows(args.calibration)
        overlap = episodes & {r["source_episode"] for r in calibration}
        if overlap:
            raise ValueError(f"L2 calibration and evaluation overlap: {sorted(overlap)[:3]}")
        thresholds = calibrate(calibration)
    else:
        thresholds = None
    l3 = report_l3(args, episodes)
    replay = OfficialReplay(args.baseline_code, args.piper_assets)
    args.output.mkdir(parents=True, exist_ok=False)
    frame_dir = args.output / "frames"
    frame_dir.mkdir()
    meta = {
        "ego2robot_commit": COMMIT,
        "manifest_sha256": hashlib.sha256(args.manifest.read_bytes()).hexdigest(),
        "piper_assets_manifest_sha256": hashlib.sha256(args.piper_assets.read_bytes()).hexdigest(),
        "l1": "pinned final mask on shared Ego2Robot targets and saved motions",
        "episode_reject_invalid_ratio": ">=0.60",
        "l2": "paper approximation" if thresholds else "not scored",
        "l2_calibration_sha256": hashlib.sha256(args.calibration.read_bytes()).hexdigest()
        if args.calibration else None,
        "l2_thresholds": thresholds,
        "l3_mode": "offline verdict import" if args.l3_results else "pending",
        "l3_models": args.l3_model or [],
        "l3_results_sha256": hashlib.sha256(args.l3_results.read_bytes()).hexdigest() if args.l3_results else None,
        "l3_input": {"type": "video", "sample_fps": 4, "prompt_reference": "arXiv:2608.02580v1 A.5"},
    }
    (args.output / "protocol.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    results = []
    for index, row in enumerate(rows):
        ep = row["source_episode"]
        l3_row = l3.get(ep, {})
        name = f"{index:04d}.npz"
        result = {"slot": row.get("slot", index), "source_episode": ep, "frames": row["frames"],
                  "frame_evidence": str(Path("frames") / name), "status": "measured", "error": "",
                  "native_pass": None, "native_signal_mismatch": None, "baseline_replay_mismatch": None,
                  "baseline_fk_residual_max_m": None, "l3_model": l3_row.get("model", "")}
        for side in ("whale", "baseline"):
            result.update({f"{side}_l1_pass": None, f"{side}_l1_l2_pass": None,
                           f"{side}_l1_l2_added_flags": None, f"{side}_l2_scored_frames": None,
                           f"{side}_l3": l3_row.get(side, "pending")})
        try:
            measured, evidence = replay.measure(row)
            native = evidence["native_valid"]
            result.update(native_pass=episode_pass(native),
                          native_signal_mismatch=int(np.count_nonzero(native != evidence["native_signal_valid"])),
                          baseline_replay_mismatch=int(np.count_nonzero(native != measured["baseline"]["valid"])),
                          baseline_fk_residual_max_m=float(evidence["native_fk_residual"].max()))
            for side, motion in measured.items():
                evidence.update({f"{side}_{key}": val for key, val in motion.items()})
                result[f"{side}_l1_pass"] = episode_pass(motion["valid"])
                if thresholds:
                    l2 = score_l2(motion, evidence, thresholds)
                    result[f"{side}_l1_l2_pass"] = episode_pass(l2["valid"])
                    result[f"{side}_l1_l2_added_flags"] = int(l2["added"].sum())
                    result[f"{side}_l2_scored_frames"] = int(l2["scored"].sum())
                    evidence.update({f"{side}_l2_{key}": val for key, val in l2.items()})
            np.savez_compressed(frame_dir / name, **evidence)
        except (OSError, KeyError, ValueError) as error:
            # Alignment/reader failures stay in the cohort as unmeasured.
            result.update(status="measurement_error", error=str(error), frame_evidence="")
            for key in ("native_pass", "native_signal_mismatch", "baseline_replay_mismatch",
                        "baseline_fk_residual_max_m"):
                result[key] = None
            for side in ("whale", "baseline"):
                for key in ("l1_pass", "l1_l2_pass", "l1_l2_added_flags", "l2_scored_frames"):
                    result[f"{side}_{key}"] = None
        results.append(result)
    with (args.output / "paired_qc.csv").open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(results[0]))
        writer.writeheader()
        writer.writerows(results)
    with (args.output / "l3_inputs.jsonl").open("w", encoding="utf-8") as file:
        for row in rows:
            payload = {"source_episode": row["source_episode"], "instruction": row["instruction"],
                       "whale_video": row["whale_video"], "baseline_video": row["baseline_video"],
                       "sample_fps": 4, "type": "video"}
            file.write(json.dumps(payload, ensure_ascii=False) + "\n")
    measured = [row for row in results if row["status"] == "measured"]
    summary = {"episodes": len(results), "measured": len(measured),
               "measurement_errors": len(results) - len(measured),
               "native_l1_pass": sum(r["native_pass"] for r in measured),
               "native_signal_different_frames": sum(r["native_signal_mismatch"] for r in measured),
               "replay_different_frames": sum(r["baseline_replay_mismatch"] for r in measured),
               "replay_frames": sum(int(r["frames"]) for r in measured),
               "paired_complete_l3": sum(r["whale_l3"] != "pending" and r["baseline_l3"] != "pending"
                                         for r in results)}
    for side in ("whale", "baseline"):
        summary[f"{side}_l1_pass"] = sum(r[f"{side}_l1_pass"] for r in measured)
        summary[f"{side}_l1_l2_pass"] = sum(r[f"{side}_l1_l2_pass"] for r in measured) if thresholds else None
        summary[f"{side}_l3_pending"] = sum(r[f"{side}_l3"] == "pending" for r in results)
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary), flush=True)
    return int(bool(summary["measurement_errors"]))


if __name__ == "__main__":
    raise SystemExit(main())
