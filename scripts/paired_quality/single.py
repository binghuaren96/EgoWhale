"""Offline Ego2Robot L1/L2 assessment of existing EgoWhale dual-Piper outputs."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
import hashlib
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import av
import h5py
import numpy as np

from run import calibrate, read_rows, score_l2
from replay import COMMIT, OfficialReplay, SIDES, arm_field, episode_pass, load_reference_hands, named_joints


FINGERS = ("IndexFinger", "MiddleFinger", "RingFinger", "LittleFinger")
JOINTS = ("Knuckle", "IntermediateBase", "IntermediateTip", "Tip")
REFERENCE_SOURCES = {
    "action_processor.py": "bca7ca59cde99d1ee2bce9a4386332002a3622affd3f54c375c0b080d509501e",
    "smoothing_processor.py": "ecf89f5cd1a11785ee8977484228ad0ccb9f53fac956378eda139ad65d1038f6",
}


def source_path(path):
    path = Path(path)
    if not path.is_file() and str(path).startswith("/mnt/workspace/"):
        return Path("/mnt/data") / path.relative_to("/mnt/workspace")
    return path


def collect(group, output, source_list):
    sources = {}
    for line in source_list.read_text(encoding="utf-8").splitlines():
        if line.strip():
            path = source_path(line.strip())
            key = "/".join((path.parent.name, path.stem))
            if key in sources:
                raise ValueError(f"Duplicated episode in source list: {key}")
            sources[key] = path
    records = []
    seen = set()
    for line in (output / "batch.jsonl").read_text(encoding="utf-8").splitlines():
        item = json.loads(line)
        key = item["episode"]
        if key in seen or key not in sources:
            raise ValueError(f"Batch/source episode mismatch: {key}")
        seen.add(key)
        records.append({"dataset": group, "episode": key, "source_hdf5": str(sources[key]),
                        "output_dir": str(output / key), "expected_frames": item["frames"],
                        "production_ok": item["ok"], "production_error": item["error"]})
    if seen != sources.keys():
        raise ValueError(f"Source list has episodes missing from generation log: {sources.keys() - seen}")
    return records


def video_info(path):
    with av.open(str(path)) as container:
        stream = container.streams.video[0]
        count = stream.frames or sum(1 for _ in container.decode(stream))
        return count, float(stream.average_rate), stream.width, stream.height


def source_hands(source, dataset, w2c):
    order = ("Thumb", *FINGERS) if dataset == "vitra" else (*FINGERS, "Thumb")
    names = ["Hand"] + [finger + part for finger in order for part in JOINTS]
    result = []
    for j, side in enumerate(SIDES):
        world = np.stack([source["transforms/" + side + name][:, :3, 3] for name in names], axis=1)
        valid = np.isfinite(world).all(axis=(1, 2))
        confidence = source.get(f"confidences/{side}Hand")
        if confidence is not None:
            valid &= confidence[:].reshape(-1) > 0
        annotated = source.get({"taco": "valid_hands", "vitra": "vitra/valid"}.get(dataset, ""))
        if annotated is not None:
            valid &= annotated[:, j].astype(bool)
        points = np.einsum("nij,nkj->nki", w2c[:, :3, :3], world) + w2c[:, None, :3, 3]
        result.append(SimpleNamespace(kpts_3d=np.where(valid[:, None, None], points, 0.0),
                                      hand_detected=valid))
    return result


class SingleAssessment:
    def __init__(self, code, assets, thresholds):
        self.replay = OfficialReplay(code, assets)
        for name, digest in REFERENCE_SOURCES.items():
            path = code / "ego2robot/processors" / name
            if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
                raise ValueError(f"Reference processor differs from {COMMIT}: {path}")
        sys.path.insert(0, str(code))
        from ego2robot.processors.action_processor import ActionProcessor
        from ego2robot.processors.smoothing_processor import SmoothingProcessor

        self.action = ActionProcessor.__new__(ActionProcessor)
        self.action.bimanual_setup = "shoulders"
        self.action.grasp_finger_mode = "index_middle"
        self.smooth = SmoothingProcessor.gaussian_process_smoothing
        self.thresholds = thresholds

    def reconstruct(self, source_path, dataset, c2w, intrinsics, fps, indices):
        w2c = np.linalg.inv(c2w)
        with h5py.File(source_path) as source:
            sequences = source_hands(source, dataset, w2c)
        ext = dict(R_c2w=c2w[:, :3, :3], t_c2w=c2w[:, :3, 3],
                   R_w2c=w2c[:, :3, :3], t_w2c=w2c[:, :3, 3])
        action = self.action
        action.fps = fps
        action._img_w, action._img_h = intrinsics["new_w"], intrinsics["new_h"]
        action._K = np.array([[intrinsics["fx"], 0, intrinsics["cx"]],
                              [0, intrinsics["fy"], intrinsics["cy"]], [0, 0, 1]])
        action.KPT_THUMB_TIP, action.KPT_INDEX_TIP, action.KPT_MIDDLE_TIP = (
            (4, 8, 12) if dataset == "vitra" else (20, 4, 8))
        targets, hands = [], []
        for side, sequence in zip(SIDES, sequences, strict=True):
            raw, valid = action._process_hand_sequence_with_extrinsics(sequence, ext, is_left=side == "left")
            refined = action._refine_actions(sequence, raw, indices, side, hand_valid_world=valid)
            targets.append(self.smooth(refined.ee_pts))
            hands.append(valid & sequence.hand_detected)
        target, hand_mask = np.stack(targets, axis=1), np.column_stack(hands)
        present = (hand_mask.sum(axis=0) >= 3) & np.any(np.abs(target) > 1e-5, axis=(0, 2))
        return target, hand_mask, present

    def assess(self, row, native):
        directory, source = Path(row["output_dir"]), Path(row["source_hdf5"])
        video, raw_video = directory / "visual/composite.mp4", source.with_suffix(".mp4")
        n, fps, _, _ = video_info(video)
        m, source_fps, src_w, src_h = video_info(raw_video)
        if (n != row["expected_frames"] or n != m or n == 0 or abs(fps - source_fps) > 1e-3):
            raise ValueError("Source and product video frame count/FPS differ")
        pieces = json.loads((directory / "pieces.json").read_text(encoding="utf-8"))
        spans = pieces["pieces"]
        if (pieces["frames"] != n or not spans or spans[0][0] != 0 or spans[-1][-1] != n
                or any(left[1] != right[0] for left, right in zip(spans, spans[1:]))):
            raise ValueError("Composited pieces do not span the complete source timeline")
        with h5py.File(source) as file:
            source_camera = file["transforms/camera"][:].astype(float)
            k = file["camera/intrinsic"][:].astype(float)
        if source_camera.shape != (n, 4, 4) or not np.isfinite(source_camera).all():
            raise ValueError("Missing or non-finite source camera transforms")
        source_hash = hashlib.sha256(source.read_bytes()).hexdigest()
        indices = np.arange(n)
        native_evidence = {}
        if native is not None:
            if native["baseline_commit"] != COMMIT or native["source_hdf5_sha256"] != source_hash:
                raise ValueError("Ego2Robot reference source fingerprint differs from current input")
            path = Path(native["baseline_trajectory"])
            parent = path.parent
            with np.load(path) as traj, np.load(parent / "cam_extrinsics.npz") as cam:
                if not np.array_equal(traj["source_frame_indices"], indices):
                    raise ValueError("Native Ego2Robot reference frame map differs")
                target = arm_field(traj, "action_pos")
                absent_error = arm_field(traj, "tracking_error")
                r, t = cam["R_c2w"], cam["t_c2w"]
                c2w = np.broadcast_to(np.eye(4), (n, 4, 4)).copy()
                c2w[:, :3, :3], c2w[:, :3, 3] = r, t
                native_evidence = {"native_valid": traj["valid"].astype(bool)}
            intrinsics = json.loads((parent / "cam_intrinsics.json").read_text(encoding="utf-8"))["left"]
            if intrinsics["fps"] != fps:
                raise ValueError("Native reference FPS differs from the source")
            hands, present = load_reference_hands(parent, indices)
        else:
            c2w = source_camera
            w, h = 426, 240
            k[0] *= w / src_w
            k[1] *= h / src_h
            intrinsics = dict(new_w=w, new_h=h, fx=k[0, 0], fy=k[1, 1], cx=k[0, 2], cy=k[1, 2])
            target, hands, present = self.reconstruct(source, row["dataset"], c2w, intrinsics, fps, indices)
            # No native solver trace is available for an arm absent from the source.
            absent_error = 0.0
            if not present.any():
                raise ValueError("Neither arm has sufficient hand evidence to reconstruct the reference")
        base = json.loads((directory / "action/base.json").read_text(encoding="utf-8"))
        if base["base_frame"] not in {"camera", "world"}:
            raise ValueError("Unknown EgoWhale base coordinate frame")
        transform = c2w if base["base_frame"] == "camera" else c2w @ np.linalg.inv(source_camera)
        bases = [transform @ np.asarray(base["bases"][s]) for s in SIDES]
        with np.load(directory / "action/ik.npz") as ik:
            if float(ik["fps"]) != fps:
                raise ValueError("IK fps differs from source video")
            joints = named_joints(ik)
        measured = self.replay.replay_motion({"whale": (joints, bases)}, intrinsics,
                                             c2w[:, :3, :3], c2w[:, :3, 3], target, hands,
                                             fps, present, absent_error)["whale"]
        evidence = dict(indices=indices, camera_rotation=c2w[:, :3, :3], target=target,
                        hand_valid=hands, arm_present=present, **native_evidence)
        l2 = score_l2(measured, evidence, self.thresholds, rate_scale=fps / 18.0)
        valid = measured["valid"]
        qc = dict(frames=n, fps=fps, source_hdf5_sha256=source_hash, video=str(video),
                  l1_valid_frames=int(valid.sum()), l1_pass=episode_pass(valid),
                  l2_scored_frames=int(l2["scored"].sum()), l2_added_invalid=int(l2["added"].sum()),
                  cumulative_valid_frames=int(l2["valid"].sum()), l1_l2_pass=episode_pass(l2["valid"]))
        evidence.update({f"l1_{k}": v for k, v in measured.items()})
        evidence.update({f"l2_{k}": v for k, v in l2.items()})
        return qc, evidence


def init_worker(code, assets, thresholds):
    global ASSESSMENT
    ASSESSMENT = SingleAssessment(code, assets, thresholds)


def one(job):
    row, native, out, slot = job
    name = f"{slot:03d}"
    final = out / "episodes" / (name + ".json")
    if final.exists():
        return json.loads(final.read_text(encoding="utf-8"))
    result = dict(row, reference="native_ego2robot" if native else "reconstructed_smoothed_ego2robot")
    if native:
        result["reference_path"] = native["baseline_trajectory"]
    if not row["production_ok"]:
        result.update(status="production_failed", reason=row["production_error"])
    else:
        try:
            metrics, evidence = ASSESSMENT.assess(row, native)
            artifact = out / "episodes" / (name + ".npz")
            tmp = artifact.with_suffix(".tmp.npz")
            np.savez_compressed(tmp, **evidence)
            tmp.replace(artifact)
            result.update(metrics, status="measured", evidence=str(artifact))
        except (OSError, KeyError, ValueError, RuntimeError, av.FFmpegError) as error:
            result.update(status="measurement_error", reason=f"{type(error).__name__}: {error}")
    temp = final.with_suffix(".tmp")
    temp.write_text(json.dumps(result, ensure_ascii=False) + "\n", encoding="utf-8")
    temp.replace(final)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--group", nargs=3, action="append", required=True, metavar=("NAME", "OUT", "SOURCES"))
    parser.add_argument("--fixed-run", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--limit-per-group", type=int)
    args = parser.parse_args()
    if len({g[0] for g in args.group}) != len(args.group):
        parser.error("Group names must be unique")
    fixed = args.fixed_run
    native = {row["source_episode"]: row for row in read_rows(fixed / "paired_manifest.csv")}
    groups = {g: collect(g, Path(out), Path(source)) for g, out, source in args.group}
    eval_keys = {r["episode"] for group in groups.values() for r in group}
    calibration = [r for ep, r in native.items() if ep not in eval_keys]
    code, assets = fixed / "code/baseline", fixed / "freeze/piper-assets.sha256"
    args.output.mkdir(parents=True, exist_ok=True)
    episode_dir = args.output / "episodes"
    episode_dir.mkdir(exist_ok=True)
    manifest = [row for g in groups.values() for row in g[:args.limit_per_group]]
    protocol_path = args.output / "protocol.json"
    protocol = {"commit": COMMIT, "groups": args.group, "manifest": manifest,
                "calibration_episodes": [r["source_episode"] for r in calibration],
                "fixed_manifest": str(fixed / "paired_manifest.csv"), "l2_reference_fps": 18,
                "l1_episode_reject_invalid_ratio": ">=0.60", "l3": "not run",
                "reference_description": "Native logged Ego2Robot targets where source matches. Otherwise official "
                                         "action refinement and position smoothing on annotated keypoints, before "
                                         "robot-solver-dependent home blending. Absent-arm fallback error is zero "
                                         "when no native trace exists."}
    if protocol_path.exists():
        saved = json.loads(protocol_path.read_text(encoding="utf-8"))
        thresholds = saved.pop("l2_thresholds")
        if protocol != saved:
            raise ValueError("Resume requires the same frozen cohort and configuration")
    else:
        thresholds = calibrate(calibration)
        protocol_path.write_text(json.dumps(dict(protocol, l2_thresholds=thresholds), indent=2) + "\n",
                                 encoding="utf-8")
    jobs = [(row, native.get(row["episode"]) if row["dataset"] == "egodex" else None, args.output, slot)
            for slot, row in enumerate(manifest)]
    results = []
    with ProcessPoolExecutor(max_workers=args.workers, initializer=init_worker,
                             initargs=(code, assets, thresholds)) as workers:
        for i, result in enumerate(workers.map(one, jobs), 1):
            results.append(result)
            if i % 10 == 0 or i == len(jobs):
                print(f"{i}/{len(jobs)} complete ({sum(r['status'] != 'measured' for r in results)} errors)", flush=True)
    with (args.output / "episode_qc.csv").open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(dict.fromkeys(k for row in results for k in row)))
        writer.writeheader()
        writer.writerows(results)
    summary = {}
    for dataset in groups:
        rows = [row for row in results if row["dataset"] == dataset]
        measured = [row for row in rows if row["status"] == "measured"]
        aggregate = dict(episodes=len(rows), measured=len(measured),
                         production_failed=sum(row["status"] == "production_failed" for row in rows),
                         measurement_errors=sum(row["status"] == "measurement_error" for row in rows))
        for key in ("frames", "l1_valid_frames", "l1_pass", "l2_scored_frames", "l2_added_invalid",
                    "cumulative_valid_frames", "l1_l2_pass"):
            aggregate[key] = sum(row[key] for row in measured)
        summary[dataset] = aggregate
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary), flush=True)
    return int(any(result["measurement_errors"] for result in summary.values()))


if __name__ == "__main__":
    raise SystemExit(main())
