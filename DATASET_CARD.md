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

- Source: comma2k19 by comma.ai, raw chunks from the official Hub copy [commaai/comma2k19](https://huggingface.co/datasets/commaai/comma2k19). The original is 2019 one-minute segments (over 33 hours) recorded on California highway 280 between San Jose and San Francisco, with two cars (a Toyota RAV4 in chunks 1 and 2, a Honda Civic in chunks 3 to 10).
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
| Episodes (segments) | 200, from 114 drives and 2 cars (160 Civic, 40 RAV4 segments) |
| Frames | 119,483 at a nominal 10 fps (3.32 hours) |
| Image size | 160 x 120 RGB, AV1 video (lossy, mean PSNR 38.4 dB against the 160 x 120 frames it was made from) |
| Size on disk | 159 MB |
| Format | LeRobotDataset v3.0 |

## How it was processed

1. Segment choice: 20 segments from each of the 10 raw chunks, drawn at random with a fixed seed per chunk. Segments with a mean CAN speed under 10 m/s were skipped. The exact segments are listed in `meta/splits.json`.
2. Video: the 20 fps road camera video was decoded, every second frame kept (10 fps) and resized to 160 x 120 with area averaging.
3. Logs: the per-frame pose (`global_pose`) and the CAN speed and steering angle were kept. CAN values are linearly interpolated to each kept frame's time.
4. Conversion: one episode per segment. The last kept frame of each segment is dropped because it has no next frame to define an action. Code: [comma2k19-lerobot](https://github.com/rkparikh77/comma2k19-lerobot).
5. Video encoding: AV1 (libsvtav1, CRF 30) with every frame a keyframe. This is lossy: over 500 random frames the PSNR against the source 160 x 120 frames is 38.4 dB on average and 34.5 dB at worst.

## Features

| Key | Shape | Unit and meaning |
|---|---|---|
| `observation.images.front` | (3, 120, 160) | Road-facing camera, RGB. |
| `observation.state` | (2,) | `speed_m_s`: CAN vehicle speed in m/s. `steering_angle_deg`: CAN steering wheel angle in degrees, **positive = steering right**. The raw comma2k19 value is positive = left; its sign is flipped here. |
| `action` | (3,) | Motion of the camera from this frame to the next kept frame, in the camera frame at this frame: `forward_m` (metres ahead), `right_m` (metres to the right, positive = right), `yaw_rad` (heading change in radians, positive = turning right). It spans `dt_s` seconds. Computed from the comma2k19 pose, not from a command sent to the car. |
| `dt_s` | scalar | Time from this frame to the next kept frame in the original log, in seconds: 0.1, or more where the camera dropped a frame. |
| `log_time_s` | scalar | Time of the frame in the original log, in seconds since the first frame of the segment. |
| `timestamp`, `frame_index`, `episode_index`, `index`, `task_index` | | Standard LeRobot columns. `timestamp` is `frame_index / 10`, not the real time. |

The episode table and `meta/splits.json` also give, for every episode, `segment`, `drive_id`, `split`, `camera_yaw_deg` and `long_steps` (see below).

### Frame conventions

The camera frame is x forward, y right, z down. With pose position `p` (ECEF, metres) and `R` the rotation matrix of the comma2k19 quaternion `[w, x, y, z]`, the action at frame `i` is the first two parts of `R_i^T (p_j - p_i)` (forward, right; the down part is not kept) and the z-rotation of `R_i^T R_j` (yaw), where `j` is the next kept frame. The comma2k19 README describes the quaternion as the one "needed to rotate from ECEF frame to local camera frame". What was checked on the data is this: the columns of `R` are the camera axes in ECEF. The first column is within 2.5 degrees of the direction of travel in all 200 episodes (`camera_yaw_deg` below).

### Checks against the car's own sensors

All from `examples/verify.py` in the code repo, on this dataset:

- Units: the median of `forward_m / dt_s` divided by CAN speed is 0.991 (0.989 on the steps where a frame was dropped). CAN speed reads about 1% higher than the speed from the pose.
- Yaw sign: frames with the published steering angle above +5 degrees (right) have a mean `yaw_rad` of +0.0047 per step; frames below -5 degrees (left) have -0.0056.
- Steering sign: within an episode, the correlation of the published steering angle with yaw rate is positive in 200 of 200 episodes (median 0.989, lowest 0.579). Over all frames pooled, the correlation of steering angle with `yaw_rad` is 0.783. The comma2k19 README does not state the sign of the raw steering angle; left-positive is what this check shows for both cars.

### The camera does not point exactly along the car

On a straight road `right_m` is not 0. Its mean is 0.071 m per step against 2.644 m forward: seen from the camera, the car travels 1.54 degrees to the right of the camera's forward axis. The angle is nearly constant within an episode and differs between episodes (0.14 to 2.46 degrees; mean 1.70 for the Civic and 0.89 for the RAV4), which is what a camera mounted with a small turn to the left would give. It is a property of the comma2k19 poses, not a frame mix-up in this conversion: `forward_m` matches CAN speed and the yaw sign matches the steering. The camera is also tilted a little (pitch and roll), and that is not removed either: `forward_m` is along the camera axis and `yaw_rad` is about the camera's own down axis.

The action is published as measured and is **not** corrected. `camera_yaw_deg` holds the angle for each episode (the median of `atan2(right_m, forward_m)`). To get motion in a frame aligned with the direction of travel, rotate `(forward_m, right_m)` of each step by minus that angle. Without this, a model can read the episode's camera mounting, and with it the car, out of `right_m`.

### Timing and dropped frames

The dataset declares 10 fps, and 99.44% of the steps are 0.1 s. In 22 of the 200 episodes the camera dropped frames. The video and the log both skip a dropped frame, so each image stays paired with its own pose, but the step across the gap is longer (this pairing was checked directly on the two episodes with about 100 dropped frames that are followed by the next minute of the same drive: their last frame continues into the next segment's first frame with a normal 0.1 s change, where a video without the gaps would be seconds behind; the other affected episodes were not checked this way): 666 steps are 0.15 s and 3 are 0.2 s (669 of 119,483; 12 of the 22 episodes have 5 or fewer such steps, the other 10 have 27 to 130). At such a step `action` is the motion over the longer time, about 1.5 times the usual `forward_m`, and `dt_s` says so. `long_steps` is the number of such steps in an episode and `max_step_s` in `meta/splits.json` its longest step. Divide `action` by `dt_s` to get rates, or drop the steps with `dt_s > 0.11`.

The action of the last frame in an episode is the motion to the segment's last kept camera frame, which is itself not in the dataset.

## Splits

Splits are by drive. A drive is one continuous recording (chunk + device id + start time); its one-minute segments look alike, so they must stay together. The 114 drives were sorted, shuffled with `numpy.random.default_rng(0)`, and 10% went to test, 10% to val and the rest to train.

| Split | Drives | Episodes | Frames | Episode range |
|---|---|---|---|---|
| train | 92 | 163 | 97,421 | 0:163 |
| val | 11 | 20 | 11,916 | 163:183 |
| test | 11 | 17 | 10,146 | 183:200 |

No drive id is shared between any two splits (checked with [leakage-check](https://github.com/rkparikh77/leakage-check)). 55 drives have more than one segment here, some of them consecutive minutes; they are always in the same split. The split is stored in three places: the `splits` episode ranges in `meta/info.json`, the `split` / `drive_id` / `segment` columns of the episode table, and `meta/splits.json` (drive to split, and one record per episode).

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
item["action"]                     # (3,) forward m, right m, yaw rad, over item["dt_s"] seconds
```

Written and read back with `lerobot` 0.7.0.

## Limitations

- Low resolution: downsampled to 160 x 120 and 10 fps. It is meant for small models and quick experiments, not for perception work.
- Lossy video: the frames are AV1-compressed (mean PSNR 38.4 dB against the downsampled source frames), so pixel values are not those of the original recording.
- 200 of the 2019 segments, about 10% of comma2k19, from 2 cars. A split by drive still shares the two cars and the same road between splits. A drive is one recording, not one day: 7 of the 11 val drives and 7 of the 11 test drives were recorded by the same car on the same day as some train drive, so weather and light can be alike across splits.
- Highway-heavy: one commute on one highway, mean speed 26.5 m/s. Slow segments were filtered out, so there is little stop-and-go or city driving.
- Open-loop data: these are logs of recorded drives. A model's actions cannot change what the camera sees, so results on this data are open-loop only.
- `action` is the measured motion of the camera, not a control command (no steering, gas or brake command is included), and the camera is not exactly aligned with the car: the direction of travel is 1.54 degrees off the camera axis on average (see above).
- 22 of the 200 episodes have dropped camera frames, so 669 steps (0.56%) span 0.15 or 0.2 s where the normal step is 0.1 s. `timestamp` assumes a constant 10 fps; use `dt_s` or `log_time_s` for the actual time.
- CAN speed and steering are held constant before the first and after the last CAN sample, which can affect the first one or two frames of an episode.
- The last 0.1 s of each segment is not included (see processing step 4).
