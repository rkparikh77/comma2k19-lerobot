# comma2k19-lerobot

Converts [comma2k19](https://github.com/commaai/comma2k19) driving segments into a [LeRobotDataset](https://github.com/huggingface/lerobot) (format v3.0), one episode per one-minute segment. Train, val and test splits are assigned by drive, so no drive appears in two splits.

This is an unofficial conversion tool. It is not made or endorsed by comma.ai or Hugging Face.

## Example

Converting 200 preprocessed segments on an Apple Silicon Mac (CPU video encoding):

```
$ comma2k19-lerobot convert --src ml-data/comma2k19/train --out ml-data/comma2k19-lerobot
{
 "episodes_per_split": {"train": 163, "val": 20, "test": 17},
 "drives_per_split": {"train": 92, "val": 11, "test": 11},
 "frames_per_split": {"train": 97421, "val": 11916, "test": 10146},
 "episodes": 200,
 "frames": 119483,
 "fps": 10,
 "seconds": 333.5,
 "out": "ml-data/comma2k19-lerobot"
}

$ python examples/verify.py ml-data/comma2k19-lerobot ml-data/comma2k19/train
format v3.0, 200 episodes, 119483 frames, 10 fps, 3.32 h, opened in 0.2 s
size on disk: 159M
info.json splits: {'train': '0:163', 'val': '163:183', 'test': '183:200'}
drives shared by train and val: 0
drives shared by train and test: 0
drives shared by val and test: 0
episodes with a camera frame gap (a step longer than 0.11 s): 22
val drives recorded by the same device on the same day as a train drive: 7 of 11
test drives recorded by the same device on the same day as a train drive: 7 of 11
camera_yaw_deg, device 99c94dc769b5d96e: 160 episodes, mean 1.70, min 0.14, max 2.46
camera_yaw_deg, device b0c9d2329ad1606b: 40 episodes, mean 0.89, min 0.53, max 1.29
steps longer than 0.11 s: 669 of 119483 (0.56%), 666 of 0.15 s, 3 of 0.20 s
forward / dt_s vs CAN speed on the long steps: median ratio 0.989
speed m/s: mean 26.5, min 0.0, max 41.4
action mean (forward m, right m, yaw rad): [2.644, 0.0711, -0.0001], std [0.704, 0.0391, 0.0027]
forward / 0.1 s vs CAN speed: median ratio 0.991
direction of travel in the camera frame, atan2(mean right, mean forward): 1.54 deg
correlation of steering angle (right-positive) with yaw: 0.783
the same per episode, with yaw rate: median 0.989, min 0.579, positive in 200 of 200
steering right of +5 deg: 8470 frames, mean yaw +0.0047 rad per step
steering left of -5 deg: 7810 frames, mean yaw -0.0056 rad per step
video vs source frames.npy, 500 random frames: PSNR mean 38.4 dB, min 34.5 dB; closer to the previous source frame than to its own: 0 of 491
```

(Output shortened: the dicts of the first command are put on one line each, and some lines of the second are left out.) A 5-segment run (`--max-segments 5`) took 4.7 s for 2,900 frames and wrote 4.3 MB.

## Install

Needs Python 3.12 or newer, because `lerobot` 0.7 does.

```
pip install comma2k19-lerobot
```

## Usage

```
comma2k19-lerobot convert --src <segments folder> --out <new folder> [--max-segments N] [--seed 0]
```

or from Python:

```python
from comma2k19_lerobot import convert
summary = convert("ml-data/comma2k19/train", "ml-data/comma2k19-lerobot")
```

Load the result, one split at a time:

```python
from lerobot.datasets import LeRobotDataset
val = LeRobotDataset("comma2k19-lerobot", root="ml-data/comma2k19-lerobot",
                     episode_filter=lambda ep: ep["split"] == "val")
```

### Input format

`--src` holds one folder per segment, named `<chunk>_<device id>_<drive start time>_<segment number>`, for example `Chunk_10_99c94dc769b5d96e_2018-11-07--20-57-42_10`. Each folder has:

- `frames.npy`: uint8 `(N, H, W, 3)` RGB, every `stride`-th frame of the 20 fps camera.
- `log.npz`: `frame_t`, `pos` (ECEF metres) and `ori` (quaternion `[w, x, y, z]`) for every 20 fps camera frame, CAN `speed` / `speed_t` and `steer` / `steer_t`, and `stride`.

[examples/fetch_comma2k19.py](https://github.com/rkparikh77/comma2k19-lerobot/blob/main/examples/fetch_comma2k19.py) downloads segments from the official Hub copy and writes this format (it needs the `ffmpeg` program). It is the script that made the data used above; it was not re-run for this repo.

### Output

| Key | Shape | Meaning |
|---|---|---|
| `observation.images.front` | (3, H, W) | Road camera, stored as AV1 video (lossy, every frame a keyframe). |
| `observation.state` | (2,) | Speed in m/s; steering wheel angle in degrees, positive = right (the raw CAN value is positive = left). |
| `action` | (3,) | Motion to the next frame in the camera frame at this frame: forward m, right m, yaw rad (positive = turning right). It spans `dt_s` seconds. |
| `log_time_s` | scalar | Seconds since the segment's first frame, from the log. |
| `dt_s` | scalar | Seconds from this frame to the next one, from the log: `1 / fps`, or more where the camera dropped a frame. |

Splits are written to `meta/info.json` (`splits`, as episode ranges), to `meta/splits.json` (drive to split, plus segment, drive id and split for every episode) and as `segment`, `drive_id` and `split` columns in the episode table, which is what `episode_filter` reads. `meta/splits.json` and the episode table also hold `camera_yaw_deg` and `long_steps` for every episode (see below).

## How it works

- Drive id: the segment folder name without its last `_<number>`.
- Splits: the sorted drive ids are shuffled with `numpy.random.default_rng(seed)`; 10% of drives go to test, 10% to val, the rest to train. Episodes are written in the order train, val, test so each split is one episode range.
- State: CAN speed and steering angle interpolated to each frame's time. The raw comma2k19 steering angle is positive when steering left (the comma2k19 README gives no sign; in all 200 segments used here it has a negative correlation with the right-positive yaw rate). It is negated here so that steering and yaw have the same sign.
- Action: with camera position `p` and rotation `R` (the rotation matrix of the comma2k19 quaternion; its columns are the camera's forward, right and down axes in ECEF), the motion from frame `i` to the next kept frame `j` is the first two parts of `R_i^T (p_j - p_i)` (forward, right; the down part is not kept) and the z-rotation of `R_i^T R_j` (yaw). The last frame of a segment has no next frame and is dropped, so the action of the last frame in an episode is the motion to that dropped frame.
- Dropped camera frames: where the camera lost a frame, the video and the log both skip it, so frame and pose stay paired and the step to the next kept frame is longer. Its action is the motion over that longer step; `dt_s` gives its length, and `long_steps` counts such steps per episode. LeRobot's `timestamp` is always `frame_index / fps`.
- Camera mounting: the action is in the frame of the windshield camera, which does not point exactly along the car. `camera_yaw_deg` is the median of `atan2(right, forward)` over an episode, in degrees: the direction of travel seen from the camera. The action is not corrected for it. To get motion in a frame aligned with the direction of travel, rotate `(forward, right)` of each step by `-camera_yaw_deg` of its episode.
- Writing: `LeRobotDataset.create`, `add_frame`, `save_episode`, `finalize` from `lerobot`, with AV1 video in which every frame is a keyframe (`g=1`). With lerobot's default (`g=2`) every second frame is predicted from the one before it; on this 160 x 120 data some of those frames decoded closer to the previous source frame than to their own. With `g=1`, `verify.py` finds none (last line of the example above).

## Uploading to the Hugging Face Hub

Nothing in this repo uploads anything. To publish a converted dataset yourself, with [DATASET_CARD.md](https://github.com/rkparikh77/comma2k19-lerobot/blob/main/DATASET_CARD.md) as its README:

```
hf auth login
cp DATASET_CARD.md ml-data/comma2k19-lerobot/README.md
hf upload <hub-username>/comma2k19-lerobot ml-data/comma2k19-lerobot . --repo-type dataset
hf repos tag create <hub-username>/comma2k19-lerobot v3.0 --repo-type dataset
```

The `v3.0` tag is how `lerobot` finds the format version of a Hub dataset. Replace `<hub-username>` in the card's loading example too. These commands were not run while building this repo. `LeRobotDataset.push_to_hub()` is not used because it would replace the card with a generated one that defaults to Apache-2.0; comma2k19 is MIT.

## Tests

```
pip install -e ".[test]"
pytest -q
```

The tests build four tiny fake segments (three drives) with a known motion per step, convert them, load them back with `LeRobotDataset`, and check shapes, fps, the action, state and time values, the step length around dropped camera frames, the reported camera yaw, video frame order, the splits, and that no drive is shared between splits (using [leakage-check](https://github.com/rkparikh77/leakage-check)).

## Limitations

- The converter reads the preprocessed `frames.npy` / `log.npz` format above, not the raw comma2k19 chunks.
- Only the features listed above are converted. Raw GNSS, IMU, radar and the other CAN signals are not.
- `fps` and `timestamp` assume a constant frame rate. Where the camera dropped a frame, a step is longer than the others; `dt_s` and `log_time_s` have the actual times.
- Actions are the measured motion of the camera, not commands sent to the car, and they are in the camera's frame, which is turned and tilted a little against the car (see `camera_yaw_deg`).
- The video is lossy.
- A drive is one recording. Two drives by the same car on the same day can land in different splits.
- CAN values are held constant before the first and after the last CAN sample, which can affect the first one or two frames of a segment.
- Tested on macOS (Apple Silicon) with `lerobot` 0.7.0 and Python 3.12. The CI workflow for Linux has not been run yet.
- See [DATASET_CARD.md](https://github.com/rkparikh77/comma2k19-lerobot/blob/main/DATASET_CARD.md) for the limits of the converted 200-segment dataset.

## Licence

MIT for this code. comma2k19 itself is MIT, Copyright (c) 2018 comma.ai. If you use the data, cite: Schafer, Santana, Haden, Biasini, "A Commute in Data: The comma2k19 Dataset", [arXiv:1812.05752](https://arxiv.org/abs/1812.05752).
