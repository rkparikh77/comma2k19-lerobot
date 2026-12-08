"""Load a converted dataset back with LeRobotDataset and print the numbers used in the README and card.

    python examples/verify.py <dataset folder>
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

t = time.time()
item = ds[len(ds) // 2]
print(f"one frame decoded in {time.time() - t:.2f} s:", {k: tuple(v.shape) for k, v in item.items() if hasattr(v, "shape")})
table = ds.hf_dataset.select_columns(["observation.state", "action", "log_time_s", "episode_index"]).with_format("numpy")[:]
state, action, log_t, ep = table["observation.state"], table["action"], table["log_time_s"].reshape(-1), table["episode_index"]
dt = np.diff(log_t, append=np.nan)
ok = (np.diff(ep, append=-1) == 0) & (np.abs(dt - 0.1) < 0.01)          # steps of 0.1 s inside an episode
print(f"speed m/s: mean {state[:, 0].mean():.1f}, min {state[:, 0].min():.1f}, max {state[:, 0].max():.1f}")
print(f"action mean (forward m, right m, yaw rad): {action.astype(float).mean(0).round(4).tolist()}, std {action.astype(float).std(0).round(4).tolist()}")
print(f"forward / 0.1 s vs CAN speed: median ratio {np.median(action[ok, 0] / 0.1 / state[ok, 0]):.3f}")
print(f"correlation of steering angle (right-positive) with yaw: {np.corrcoef(state[:, 1], action[:, 2])[0, 1]:.3f}")
