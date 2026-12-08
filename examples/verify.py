"""Load a converted dataset back with LeRobotDataset and print the numbers used in the README and card.

    python examples/verify.py <dataset folder> [<source segments folder>]

With the source folder it also compares decoded video frames with the source frames.npy.
"""
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
from leakage_check import group_overlap
from lerobot.datasets import LeRobotDataset

root = Path(sys.argv[1])
t = time.time()
ds = LeRobotDataset("comma2k19-lerobot", root=root)
info = json.loads((root / "meta" / "info.json").read_text())
sp = json.loads((root / "meta" / "splits.json").read_text())
print(f"format {info['codebase_version']}, {ds.num_episodes} episodes, {len(ds)} frames, {ds.fps} fps, "
      f"{len(ds) / ds.fps / 3600:.2f} h, opened in {time.time() - t:.1f} s")
print("size on disk:", subprocess.run(["du", "-sh", str(root)], capture_output=True, text=True).stdout.split()[0])
print("info.json splits:", info["splits"])
for k in ("drives_per_split", "episodes_per_split", "frames_per_split"):
    print(k, sp[k])
drives = {s: [e["drive_id"] for e in sp["episodes"] if e["split"] == s] for s in ("train", "val", "test")}
for a, b in (("train", "val"), ("train", "test"), ("val", "test")):
    shared = group_overlap(drives[a], drives[b]).shared_groups
    assert shared == [], shared
    print(f"drives shared by {a} and {b}: {len(shared)}")
names = [e["segment"].split("_") for e in sp["episodes"]]                  # Chunk, n, device id, start time, segment number
print("segments per chunk:", sorted({int(c): sum(n[1] == c for n in names) for c in {n[1] for n in names}}.items()))
print(f"drive ids: {len({e['drive_id'] for e in sp['episodes']})}, (device, start time) pairs ignoring the chunk: "
      f"{len({(n[2], n[3]) for n in names})}, recording devices: {len({n[2] for n in names})}")
print("episodes with a camera frame gap (a step longer than 0.11 s):", sum(e["max_step_s"] > 0.11 for e in sp["episodes"]))
day = lambda e: (e["segment"].split("_")[2], e["segment"].split("_")[3][:10])           # device id, calendar day
train_days = {day(e) for e in sp["episodes"] if e["split"] == "train"}
for s in ("val", "test"):
    d = {e["drive_id"]: day(e) in train_days for e in sp["episodes"] if e["split"] == s}
    print(f"{s} drives recorded by the same device on the same day as a train drive: {sum(d.values())} of {len(d)}")
yaw_by_device = {}
for e in sp["episodes"]:
    yaw_by_device.setdefault(e["segment"].split("_")[2], []).append(e["camera_yaw_deg"])
for dev, y in sorted(yaw_by_device.items()):
    print(f"camera_yaw_deg, device {dev}: {len(y)} episodes, mean {np.mean(y):.2f}, min {np.min(y):.2f}, max {np.max(y):.2f}")

t = time.time()
item = ds[len(ds) // 2]
print(f"one frame decoded in {time.time() - t:.2f} s:", {k: tuple(v.shape) for k, v in item.items() if hasattr(v, "shape")})
table = ds.hf_dataset.select_columns(["observation.state", "action", "log_time_s", "dt_s", "episode_index"]).with_format("numpy")[:]
state, action, log_t, ep = table["observation.state"], table["action"], table["log_time_s"].reshape(-1), table["episode_index"]
dt = table["dt_s"].reshape(-1)
same = np.diff(ep, append=-1) == 0                                       # this row and the next are one episode
assert np.allclose(np.diff(log_t, append=np.nan)[same], dt[same], atol=2e-3)   # dt_s is the time to the next frame
long = dt > 0.11
moving = state[:, 0] > 1                                                 # the speed ratios below need speed > 0
print(f"steps longer than 0.11 s: {long.sum()} of {len(dt)} ({100 * long.mean():.2f}%), "
      + ", ".join(f"{n} of {v:.2f} s" for v, n in zip(*np.unique(dt[long].round(2), return_counts=True))))
print(f"forward / dt_s vs CAN speed on the long steps: median ratio {np.median(action[long & moving, 0] / dt[long & moving] / state[long & moving, 0]):.3f}")
ok = ~long & moving
print(f"speed m/s: mean {state[:, 0].mean():.1f}, min {state[:, 0].min():.1f}, max {state[:, 0].max():.1f}")
print(f"action mean (forward m, right m, yaw rad): {action.astype(float).mean(0).round(4).tolist()}, std {action.astype(float).std(0).round(4).tolist()}")
print(f"forward / 0.1 s vs CAN speed: median ratio {np.median(action[ok, 0] / 0.1 / state[ok, 0]):.3f}")
print(f"direction of travel in the camera frame, atan2(mean right, mean forward): "
      f"{np.degrees(np.arctan2(action[:, 1].mean(), action[:, 0].mean())):.2f} deg")
print(f"correlation of steering angle (right-positive) with yaw: {np.corrcoef(state[:, 1], action[:, 2])[0, 1]:.3f}")
r = np.array([np.corrcoef(state[ep == e, 1], action[ep == e, 2] / dt[ep == e])[0, 1] for e in np.unique(ep)])
print(f"the same per episode, with yaw rate: median {np.median(r):.3f}, min {r.min():.3f}, positive in {(r > 0).sum()} of {len(r)}")
for name, m in (("steering right of +5 deg", state[:, 1] > 5), ("steering left of -5 deg", state[:, 1] < -5)):
    print(f"{name}: {m.sum()} frames, mean yaw {action[m, 2].mean():+.4f} rad per step")

if len(sys.argv) > 2:                                                    # decoded video against the source frames
    seg = {e["episode_index"]: e["segment"] for e in sp["episodes"]}
    psnr, stale = [], []
    for i in np.random.default_rng(0).choice(len(ds), 500, replace=False):
        item = ds[int(i)]
        k, src = int(item["frame_index"]), np.load(Path(sys.argv[2]) / seg[int(item["episode_index"])] / "frames.npy", mmap_mode="r")
        got = item["observation.images.front"].permute(1, 2, 0).numpy() * 255
        mse = lambda a: ((a.astype(float) - got) ** 2).mean()
        psnr.append(10 * np.log10(255 ** 2 / mse(src[k])))
        if k and float(item["observation.state"][0]) > 1:                # moving, and there is a frame before
            stale.append(mse(src[k - 1]) < mse(src[k]))
    print(f"video vs source frames.npy, 500 random frames: PSNR mean {np.mean(psnr):.1f} dB, min {np.min(psnr):.1f} dB; "
          f"closer to the previous source frame than to its own: {sum(stale)} of {len(stale)}")
