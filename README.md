# comma2k19-lerobot

Converts [comma2k19](https://github.com/commaai/comma2k19) driving segments into a [LeRobotDataset](https://github.com/huggingface/lerobot) (format v3.0), one episode per one-minute segment. Train, val and test splits are assigned by drive, so no drive appears in two splits.

This is an unofficial conversion tool. It is not made or endorsed by comma.ai or Hugging Face.

## Example

Converting 200 preprocessed segments on an Apple Silicon laptop (CPU video encoding):

```
$ comma2k19-lerobot convert --src ml-data/comma2k19/train --out ml-data/comma2k19-lerobot
{
 "episodes_per_split": {"train": 163, "val": 20, "test": 17},
 "drives_per_split": {"train": 92, "val": 11, "test": 11},
 "frames_per_split": {"train": 97421, "val": 11916, "test": 10146},
 "episodes": 200,
 "frames": 119483,
 "fps": 10,
 "seconds": 234.1,
 "out": "ml-data/comma2k19-lerobot"
}

$ python examples/verify.py ml-data/comma2k19-lerobot
format v3.0, 200 episodes, 119483 frames, 10 fps, 3.32 h, opened in 0.2 s
size on disk: 100M
info.json splits: {'train': '0:163', 'val': '163:183', 'test': '183:200'}
drives shared by train and val: 0
drives shared by train and test: 0
drives shared by val and test: 0
episodes with a camera frame gap (a step longer than 0.11 s): 22
speed m/s: mean 26.5, min 0.0, max 41.4
action mean (forward m, right m, yaw rad): [2.644, 0.0711, -0.0001], std [0.704, 0.0391, 0.0027]
forward / 0.1 s vs CAN speed: median ratio 0.991
correlation of steering angle (right-positive) with yaw: 0.783
```

(Output shortened: the first command is printed here with the three dicts on one line each, and three lines of the second are left out.) A 5-segment run (`--max-segments 5`) took 3.9 s for 2,900 frames and wrote 2.7 MB.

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
| `observation.images.front` | (3, H, W) | Road camera, stored as AV1 video. |
| `observation.state` | (2,) | Speed in m/s; steering wheel angle in degrees, positive = right. |
| `action` | (3,) | Motion to the next frame in the camera frame at this frame: forward m, right m, yaw rad (positive = turning right). |
| `log_time_s` | (1,) | Seconds since the segment's first frame, from the log. |

Splits are written to `meta/info.json` (`splits`, as episode ranges), to `meta/splits.json` (drive to split, plus segment, drive id and split for every episode) and as `segment`, `drive_id` and `split` columns in the episode table, which is what `episode_filter` reads.

## How it works

- Drive id: the segment folder name without its last `_<number>`.
- Splits: the sorted drive ids are shuffled with `numpy.random.default_rng(seed)`; 10% of drives go to test, 10% to val, the rest to train. Episodes are written in the order train, val, test so each split is one episode range.
- State: CAN speed and steering angle interpolated to each frame's time. comma2k19 steering is left-positive; it is negated here so that steering and yaw have the same sign.
- Action: with camera position `p` and rotation `R` (camera frame to ECEF; x forward, y right, z down), the motion from frame `i` to the next kept frame `j` is `R_i^T (p_j - p_i)` (forward, right) and the z-rotation of `R_i^T R_j` (yaw). The last frame of a segment has no next frame and is dropped.
- Writing: `LeRobotDataset.create`, `add_frame`, `save_episode`, `finalize` from `lerobot`.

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

The tests build four tiny fake segments (three drives) with a known motion per step, convert them, load them back with `LeRobotDataset`, and check shapes, fps, the action, state and time values, video frame order, the splits, and that no drive is shared between splits (using [leakage-check](https://github.com/rkparikh77/leakage-check)).

## Limitations

- The converter reads the preprocessed `frames.npy` / `log.npz` format above, not the raw comma2k19 chunks.
- Only the features listed above are converted. Raw GNSS, IMU, radar and the other CAN signals are not.
- Timestamps assume a constant frame rate. Where the camera dropped a frame, a step is longer than the others; `log_time_s` has the real time.
- Actions are the measured motion of the camera, not commands sent to the car.
- Tested on macOS (Apple Silicon) with `lerobot` 0.7.0 and Python 3.12. The CI workflow for Linux has not been run yet.
- See [DATASET_CARD.md](https://github.com/rkparikh77/comma2k19-lerobot/blob/main/DATASET_CARD.md) for the limits of the converted 200-segment dataset.

## Licence

MIT for this code. comma2k19 itself is MIT, Copyright (c) 2018 comma.ai. If you use the data, cite: Schafer, Santana, Haden, Biasini, "A Commute in Data: The comma2k19 Dataset", [arXiv:1812.05752](https://arxiv.org/abs/1812.05752).
