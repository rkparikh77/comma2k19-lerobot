"""Convert preprocessed comma2k19 segments into a LeRobotDataset with splits by drive.

Input: one folder per 1-minute segment, named `<chunk>_<dongle>_<drive start time>_<segment number>`:
  frames.npy  uint8 (N, H, W, 3) RGB, every `stride`-th frame of the 20 fps camera
  log.npz     frame_t (s), pos (ECEF m) and ori (quaternion [w, x, y, z], device frame -> ECEF) for
              every 20 fps camera frame; CAN speed (m/s) and steering angle (deg, left-positive)
              with their own timestamps; stride.
The device (camera) frame is x forward, y right, z down. It is the frame of the windshield-mounted
camera, not of the car body: see `camera_yaw_deg` in `load_segment`.
"""
from __future__ import annotations

import json
import os
import time
from pathlib import Path

import numpy as np

__version__ = "0.1.0"
CAMERA_FPS = 20                                   # comma2k19 road camera
IMAGE, STATE, ACTION, LOG_TIME, DT = "observation.images.front", "observation.state", "action", "log_time_s", "dt_s"
SPLITS = ("train", "val", "test")


def drive_id(segment: str) -> str:
    """Segment folder name minus the trailing segment number: chunk + dongle + drive start time."""
    return os.path.basename(os.path.normpath(segment)).rsplit("_", 1)[0]


def assign_splits(drives, seed: int = 0, val: float = 0.1, test: float = 0.1) -> dict[str, str]:
    """Shuffle the sorted unique drives with a fixed seed; whole drives go to test, then val, then train.
    With 3 or more drives, val and test each get at least one."""
    drives = sorted(set(drives))
    order = [drives[i] for i in np.random.default_rng(seed).permutation(len(drives))]
    floor = 1 if len(drives) >= 3 else 0
    n_test, n_val = max(floor, round(test * len(drives))), max(floor, round(val * len(drives)))
    return {d: "test" if i < n_test else "val" if i < n_test + n_val else "train" for i, d in enumerate(order)}


def quat_to_rot(q):
    """[w, x, y, z] (N, 4) -> rotation matrices (N, 3, 3)."""
    q = q / np.linalg.norm(q, axis=1, keepdims=True)
    w, x, y, z = q.T
    return np.stack([
        np.stack([1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)], -1),
        np.stack([2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)], -1),
        np.stack([2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)], -1)], 1)


def ego_motion(pos, ori, i, j):
    """Motion of the car from log index i to j, in the car's frame at i:
    (forward m, right m, yaw rad; positive yaw = turning right)."""
    R = quat_to_rot(ori)
    d = np.einsum("nji,nj->ni", R[i], pos[j] - pos[i])                   # R_i^T (p_j - p_i)
    rel = np.einsum("nji,njk->nik", R[i], R[j])                          # R_i^T R_j
    return np.stack([d[:, 0], d[:, 1], np.arctan2(rel[:, 1, 0], rel[:, 0, 0])], -1)


def load_segment(seg_dir) -> dict:
    """Frames, state, action, log time and time to the next frame for every frame that has a next frame.
    `camera_yaw_deg` is the median direction of travel in the camera frame, atan2(right, forward) in
    degrees over steps longer than 1 m: about 0 for a camera that points where the car goes."""
    frames = np.load(os.path.join(seg_dir, "frames.npy"), mmap_mode="r")
    z = np.load(os.path.join(seg_dir, "log.npz"))
    stride, t = int(z["stride"]), z["frame_t"]
    i = np.arange(len(frames)) * stride
    i = i[i + stride < len(t)]                                           # the last frame has no next step
    if not (np.isfinite(z["pos"]).all() and np.isfinite(z["ori"]).all()):
        raise ValueError(f"{seg_dir}: pose has NaN or inf")
    state = np.stack([np.interp(t[i], z["speed_t"], z["speed"].reshape(-1)),
                      -np.interp(t[i], z["steer_t"], z["steer"].reshape(-1))], -1)   # CAN is left-positive
    action, dt = ego_motion(z["pos"], z["ori"], i, i + stride), t[i + stride] - t[i]
    moving = action[:, 0] > 1.0
    return {"frames": frames[:len(i)], "state": state.astype(np.float32), "action": action.astype(np.float32),
            "log_time": (t[i] - t[0]).astype(np.float32), "dt": dt.astype(np.float32), "fps": CAMERA_FPS // stride,
            "max_step_s": float(dt.max()), "long_steps": int((dt > 1.1 * stride / CAMERA_FPS).sum()),
            "camera_yaw_deg": float(np.degrees(np.median(np.arctan2(action[moving, 1], action[moving, 0])))) if moving.any() else None,
            "source": str(z["source"]) if "source" in z else ""}


def convert(src, out, max_segments: int | None = None, seed: int = 0, repo_id: str = "comma2k19-lerobot") -> dict:
    """Write one episode per segment folder in `src` to a new LeRobotDataset at `out`.
    Episodes are ordered train, val, test so the splits are contiguous episode ranges in meta/info.json.
    The video is AV1 with every frame a keyframe (g=1). With lerobot's default (g=2) every second frame
    is predicted from the one before, and at 160 x 120 about 1 in 10 of those came out closer to the
    previous source frame than to its own."""
    import pyarrow as pa
    import pyarrow.parquet as pq
    from lerobot.configs.video import RGBEncoderConfig
    from lerobot.datasets import LeRobotDataset

    out = Path(out)
    if out.exists():
        raise FileExistsError(f"{out} already exists; choose a new folder")
    segs = sorted(d for d in os.listdir(src) if os.path.exists(os.path.join(src, d, "log.npz")))[:max_segments]
    if not segs:
        raise FileNotFoundError(f"no segment folders with log.npz in {src}")
    split_of = assign_splits([drive_id(s) for s in segs], seed)
    segs.sort(key=lambda s: (SPLITS.index(split_of[drive_id(s)]), s))

    first = load_segment(os.path.join(src, segs[0]))
    features = {
        IMAGE: {"dtype": "video", "shape": first["frames"].shape[1:], "names": ["height", "width", "channels"]},
        STATE: {"dtype": "float32", "shape": (2,), "names": ["speed_m_s", "steering_angle_deg"]},
        ACTION: {"dtype": "float32", "shape": (3,), "names": ["forward_m", "right_m", "yaw_rad"]},
        LOG_TIME: {"dtype": "float32", "shape": (1,), "names": None},
        DT: {"dtype": "float32", "shape": (1,), "names": None},
    }
    ds = LeRobotDataset.create(repo_id, fps=first["fps"], features=features, root=out, robot_type="car",
                               rgb_encoder=RGBEncoderConfig(g=1))
    start, episodes = time.time(), []
    for ep, s in enumerate(segs):
        seg = load_segment(os.path.join(src, s))
        if seg["fps"] != ds.fps or seg["frames"].shape[1:] != first["frames"].shape[1:]:
            raise ValueError(f"{s}: fps or image size differs from the first segment")
        for k in range(len(seg["frames"])):
            ds.add_frame({"task": "drive", IMAGE: np.asarray(seg["frames"][k]), STATE: seg["state"][k],
                          ACTION: seg["action"][k], LOG_TIME: seg["log_time"][k:k + 1], DT: seg["dt"][k:k + 1]})
        ds.save_episode()
        episodes.append({"episode_index": ep, "segment": s, "drive_id": drive_id(s), "split": split_of[drive_id(s)],
                         "source": seg["source"], "frames": len(seg["frames"]), "max_step_s": round(seg["max_step_s"], 4),
                         "long_steps": seg["long_steps"],
                         "camera_yaw_deg": None if seg["camera_yaw_deg"] is None else round(seg["camera_yaw_deg"], 3)})
    ds.finalize()
    seconds = time.time() - start

    # lerobot writes splits = {"train": "0:N"}; replace it with the three contiguous episode ranges
    counts = {sp: sum(e["split"] == sp for e in episodes) for sp in SPLITS}
    edges = np.cumsum([0] + [counts[sp] for sp in SPLITS])
    info_path = out / "meta" / "info.json"
    info = json.loads(info_path.read_text())
    info["splits"] = {sp: f"{edges[k]}:{edges[k + 1]}" for k, sp in enumerate(SPLITS)}
    info_path.write_text(json.dumps(info, indent=4))
    # drive_id / split / segment columns in the episode table, so episode_filter can select a split
    by_ep = {e["episode_index"]: e for e in episodes}
    for f in sorted((out / "meta" / "episodes").rglob("*.parquet")):
        table = pq.read_table(f)
        for col in ("segment", "drive_id", "split", "camera_yaw_deg", "long_steps"):
            table = table.append_column(col, pa.array([by_ep[e][col] for e in table["episode_index"].to_pylist()]))
        pq.write_table(table, f)
    summary = {"seed": seed, "method": "drives shuffled with numpy default_rng(seed); 10% test, 10% val, rest train",
               "episodes_per_split": counts,
               "drives_per_split": {sp: sum(v == sp for v in split_of.values()) for sp in SPLITS},
               "frames_per_split": {sp: sum(e["frames"] for e in episodes if e["split"] == sp) for sp in SPLITS},
               "drives": dict(sorted(split_of.items())), "episodes": episodes}
    (out / "meta" / "splits.json").write_text(json.dumps(summary, indent=1))
    return {**{k: summary[k] for k in ("episodes_per_split", "drives_per_split", "frames_per_split")},
            "episodes": len(episodes), "frames": sum(e["frames"] for e in episodes), "fps": ds.fps,
            "seconds": round(seconds, 1), "out": str(out)}
