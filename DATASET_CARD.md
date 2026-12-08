---
license: mit
task_categories:
- robotics
tags:
- LeRobot
- autonomous-driving
- comma2k19
- world-model
configs:
- config_name: default
  data_files: data/*/*.parquet
---

# comma2k19 in LeRobotDataset format (unofficial, 200-segment subset)

A small, downsampled subset of the [comma2k19](https://github.com/commaai/comma2k19) highway driving dataset, converted to [LeRobotDataset](https://github.com/huggingface/lerobot) v3.0. Each one-minute segment is one episode with the road camera, speed, steering angle and the car's motion to the next frame, and the train/val/test split is by drive so no drive is in two splits.

This is an unofficial conversion. It is not made, reviewed or endorsed by comma.ai or Hugging Face.

## Source and licence

- Source: comma2k19 by comma.ai, raw chunks from the official Hub copy [commaai/comma2k19](https://huggingface.co/datasets/commaai/comma2k19). The original is 2019 one-minute segments (over 33 hours) recorded on California highway 280 between San Jose and San Francisco.
- Licence: MIT, Copyright (c) 2018 comma.ai ([LICENSE](https://github.com/commaai/comma2k19/blob/master/LICENSE)). This conversion is released under the same licence.
- Paper: Harald Schafer, Eder Santana, Andrew Haden, Riccardo Biasini. "A Commute in Data: The comma2k19 Dataset". [arXiv:1812.05752](https://arxiv.org/abs/1812.05752), 2018.

```text
@misc{1812.05752,
Author = {Harald Schafer and Eder Santana and Andrew Haden and Riccardo Biasini},
Title = {A Commute in Data: The comma2k19 Dataset},
Year = {2018},
Eprint = {arXiv:1812.05752},
}
```

## What is in it

| | |
|---|---|
| Episodes (segments) | 200, from 114 drives and 2 recording devices |
| Frames | 119,483 at 10 fps (3.32 hours) |
| Image size | 160 x 120 RGB, AV1 video (lossy) |
| Size on disk | 100 MB |
| Format | LeRobotDataset v3.0 |

## How it was processed

1. Segment choice: 20 segments from each of the 10 raw chunks, drawn at random with a fixed seed per chunk. Segments with a mean CAN speed under 10 m/s were skipped. The exact segments are listed in `meta/splits.json`.
2. Video: the 20 fps road camera video was decoded, every second frame kept (10 fps) and resized to 160 x 120 with area averaging.
3. Logs: the per-frame pose (`global_pose`) and the CAN speed and steering angle were kept. CAN values are linearly interpolated to each kept frame's time.
4. Conversion: one episode per segment. The last kept frame of each segment is dropped because it has no next frame to define an action. Code: [comma2k19-lerobot](https://github.com/rkparikh77/comma2k19-lerobot).

## Features

| Key | Shape | Unit and meaning |
|---|---|---|
| `observation.images.front` | (3, 120, 160) | Road-facing camera, RGB. |
| `observation.state` | (2,) | `speed_m_s`: CAN vehicle speed in m/s. `steering_angle_deg`: CAN steering wheel angle in degrees, sign flipped so positive = steering right. |
| `action` | (3,) | Motion of the camera from this frame to the next kept frame, in the camera frame at this frame: `forward_m` (metres ahead), `right_m` (metres to the right), `yaw_rad` (heading change in radians, positive = turning right). Computed from the comma2k19 pose, not from a command sent to the car. |
| `log_time_s` | scalar | Time of the frame in the original log, in seconds since the first frame of the segment. |
| `timestamp`, `frame_index`, `episode_index`, `index`, `task_index` | | Standard LeRobot columns. `timestamp` is `frame_index / 10`. |

Frame conventions: the camera (device) frame is x forward, y right, z down. With pose position `p` (ECEF, metres) and rotation `R` (camera frame to ECEF), the action at frame `i` is `R_i^T (p_j - p_i)` for the forward and right parts and the z-rotation of `R_i^T R_j` for yaw, where `j` is the next kept frame.

Checks on this conversion (from `examples/verify.py` in the code repo): the median of `forward_m / 0.1 s` divided by CAN speed is 0.991, and the correlation between steering angle and `yaw_rad` is 0.783, so the units and the right-positive signs agree with each other.

## Splits

Splits are by drive. A drive is one continuous recording (chunk + device id + start time); its one-minute segments look alike, so they must stay together. The 114 drives were sorted, shuffled with `numpy.random.default_rng(0)`, and 10% went to test, 10% to val and the rest to train.

| Split | Drives | Episodes | Frames | Episode range |
|---|---|---|---|---|
| train | 92 | 163 | 97,421 | 0:163 |
| val | 11 | 20 | 11,916 | 163:183 |
| test | 11 | 17 | 10,146 | 183:200 |

No drive id is shared between any two splits (checked with [leakage-check](https://github.com/rkparikh77/leakage-check)). The split is stored in three places: the `splits` episode ranges in `meta/info.json`, the `split` / `drive_id` / `segment` columns of the episode table, and `meta/splits.json` (drive to split, and one record per episode).

The Hub dataset viewer shows all frames as one "train" table. Use the episode ranges or the filter below to get the real splits.

## Loading

```python
from lerobot.datasets import LeRobotDataset

repo = "<hub-username>/comma2k19-lerobot"
train = LeRobotDataset(repo, episode_filter=lambda ep: ep["split"] == "train")
val = LeRobotDataset(repo, episode_filter=lambda ep: ep["split"] == "val")
test = LeRobotDataset(repo, episode_filter=lambda ep: ep["split"] == "test")

item = train[0]
item["observation.images.front"]   # float tensor (3, 120, 160) in [0, 1]
item["observation.state"]          # (2,) speed m/s, steering angle deg
item["action"]                     # (3,) forward m, right m, yaw rad
```

Written and read back with `lerobot` 0.7.0.

## Limitations

- Downsampled to 160 x 120 and 10 fps and stored as lossy video. It is meant for small models and quick experiments, not for perception work.
- 200 of the 2019 segments, about 10% of comma2k19, from 2 recording devices. A split by drive still shares the two cars and the same road between splits.
- Highway-heavy: one commute on one highway, mean speed 26.5 m/s. Slow segments were filtered out, so there is little stop-and-go or city driving.
- Open-loop data: these are logs of recorded drives. A model's actions cannot change what the camera sees, so results on this data are open-loop only.
- `action` is measured motion, not a control command, and it is the motion of the camera, which is not exactly aligned with the car: the mean `right_m` is 0.071 m per step where a perfectly aligned camera would give about 0.
- 22 of the 200 episodes have a dropped camera frame in the original log, so a few steps span about 0.15 s where the normal step is 0.1 s. `timestamp` assumes a constant 10 fps; use `log_time_s` for the actual time. `max_step_s` in `meta/splits.json` marks those episodes.
- The last 0.1 s of each segment is not included (see processing step 4).
