"""Runs without the real data: tiny fake segments with a known constant motion per step."""
import json

import numpy as np
import pytest
from leakage_check import group_overlap

from comma2k19_lerobot import ACTION, IMAGE, LOG_TIME, STATE, assign_splits, convert, drive_id, ego_motion
from comma2k19_lerobot.cli import main

N, H, W, STRIDE = 12, 48, 64, 2           # 12 camera frames kept -> 11 dataset frames per episode
STEP = (1.5, 0.2, 0.05)                   # forward m, right m, yaw rad (right turn) per kept frame
SEGMENTS = ["Chunk_1_aaaa_2018-01-01--00-00-00_3", "Chunk_1_aaaa_2018-01-01--00-00-00_4",   # same drive
            "Chunk_1_bbbb_2018-01-02--00-00-00_0", "Chunk_2_cccc_2018-01-03--00-00-00_7"]


def rot_z(a):
    return np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1]])


def quat_mul(a, b):
    w1, x1, y1, z1 = a
    w2, x2, y2, z2 = b
    return np.array([w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2, w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
                     w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2, w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2])


def make_segment(d, t0=100.0):
    """Car starts at an arbitrary ECEF pose and repeats STEP in its own frame. Log entries between
    kept frames hold garbage poses, so the test fails if the converter ignores the stride."""
    d.mkdir(parents=True)
    q0 = np.array([0.5, 0.5, 0.5, 0.5])                                 # 120 deg about (1, 1, 1): x->y, y->z, z->x
    R0 = np.array([[0.0, 0, 1], [1, 0, 0], [0, 1, 0]])
    f, r, yaw = STEP
    pos, ori = np.full((N * STRIDE, 3), 1e6), np.tile([1.0, 0, 0, 0], (N * STRIDE, 1))
    p, th = np.zeros(3), 0.0
    for k in range(N):
        pos[k * STRIDE] = R0 @ p + [-2.7e6, -4.2e6, 3.8e6]
        ori[k * STRIDE] = quat_mul(q0, [np.cos(th / 2), 0, 0, np.sin(th / 2)])   # yaw about z (down)
        p, th = p + rot_z(th) @ [f, r, 0], th + yaw
    frame_t = t0 + 0.05 * np.arange(N * STRIDE)
    can_t = t0 + np.linspace(-0.1, 2.0, 50)
    yy, xx = np.mgrid[0:H, 0:W]
    frames = np.stack([np.stack([xx * 3 + 4 * k, yy * 4, xx + yy + 50], -1) for k in range(N)]).astype(np.uint8)
    np.save(d / "frames.npy", frames)
    np.savez(d / "log.npz", frame_t=frame_t, pos=pos, ori=ori, speed_t=can_t, speed=(5 + 2 * (can_t - t0))[:, None],
             steer_t=can_t, steer=10 * (can_t - t0), stride=STRIDE, source=d.name)
    return frames


@pytest.fixture(scope="module")
def converted(tmp_path_factory):
    from lerobot.datasets import LeRobotDataset
    root = tmp_path_factory.mktemp("c2k")
    frames = [make_segment(root / "src" / s) for s in SEGMENTS][0]
    summary = convert(root / "src", root / "out")
    return LeRobotDataset("comma2k19-lerobot", root=root / "out", video_backend="pyav"), summary, root / "out", frames


def test_drive_id():
    assert drive_id("/x/Chunk_10_99c94dc769b5d96e_2018-11-07--20-57-42_10/") == "Chunk_10_99c94dc769b5d96e_2018-11-07--20-57-42"


def test_ego_motion_signs():
    """Identity start pose; next pose is 2 m ahead, 0.5 m right, turned 0.1 rad about z (down) = right."""
    pos = np.array([[0.0, 0, 0], [2.0, 0.5, 0]])
    ori = np.array([[1.0, 0, 0, 0], [np.cos(0.05), 0, 0, np.sin(0.05)]])
    np.testing.assert_allclose(ego_motion(pos, ori, np.array([0]), np.array([1])), [[2.0, 0.5, 0.1]], atol=1e-12)


def test_assign_splits_is_deterministic_and_covers_all():
    drives = [f"d{i}" for i in range(20)]
    a = assign_splits(drives, seed=0)
    assert a == assign_splits(drives[::-1] + drives, seed=0)
    assert sorted(a.values()).count("test") == 2 and sorted(a.values()).count("val") == 2
    assert a != assign_splits(drives, seed=1)
    assert set(assign_splits(["a", "b", "c"]).values()) == {"train", "val", "test"}


def test_shapes_fps_and_version(converted):
    ds, summary, out, _ = converted
    assert ds.fps == 10 and ds.num_episodes == 4 and len(ds) == 4 * (N - 1) == summary["frames"]
    assert json.loads((out / "meta" / "info.json").read_text())["codebase_version"] == "v3.0"
    item = ds[0]
    assert item[IMAGE].shape == (3, H, W) and item[STATE].shape == (2,) and item[ACTION].shape == (3,)
    assert item["task"] == "drive"


def test_action_state_and_time_match_hand_computed(converted):
    ds = converted[0]
    for idx in range(len(ds)):
        item = ds[idx]
        k = int(item["frame_index"])
        np.testing.assert_allclose(item[ACTION].numpy(), STEP, atol=1e-5)
        np.testing.assert_allclose(item[STATE].numpy(), [5 + 2 * 0.1 * k, -10 * 0.1 * k], atol=1e-4)
        np.testing.assert_allclose(item[LOG_TIME].numpy(), [0.1 * k], atol=1e-5)
        np.testing.assert_allclose(float(item["timestamp"]), 0.1 * k, atol=1e-5)


def test_video_frames_match_source(converted):
    ds, _, out, frames = converted
    splits = json.loads((out / "meta" / "splits.json").read_text())
    ep = next(e for e in splits["episodes"] if e["segment"] == SEGMENTS[0])["episode_index"]
    start = int(ds.meta.episodes[ep]["dataset_from_index"])
    for k in (0, 5, N - 2):
        got = ds[start + k][IMAGE].permute(1, 2, 0).numpy() * 255
        assert np.abs(got - frames[k]).mean() < 6                       # lossy AV1; a shift of one frame would be 4
        assert np.abs(got - frames[k]).mean() < np.abs(got - frames[k + 1]).mean()


def test_no_drive_in_two_splits(converted):
    ds, summary, out, _ = converted
    eps = json.loads((out / "meta" / "splits.json").read_text())["episodes"]
    drives = {sp: [e["drive_id"] for e in eps if e["split"] == sp] for sp in ("train", "val", "test")}
    assert all(drives.values())                                         # 3 drives -> every split is non-empty
    for a, b in (("train", "val"), ("train", "test"), ("val", "test")):
        assert group_overlap(drives[a], drives[b]).shared_groups == []
    two = [e["split"] for e in eps if e["drive_id"] == drive_id(SEGMENTS[0])]
    assert len(two) == 2 and len(set(two)) == 1                         # both segments of one drive stay together


def test_info_ranges_and_episode_table_agree_with_split_file(converted):
    from lerobot.datasets import LeRobotDataset
    ds, summary, out, _ = converted
    eps = json.loads((out / "meta" / "splits.json").read_text())["episodes"]
    ranges = json.loads((out / "meta" / "info.json").read_text())["splits"]
    for sp, r in ranges.items():
        lo, hi = map(int, r.split(":"))
        assert [e["episode_index"] for e in eps if e["split"] == sp] == list(range(lo, hi))
    for e in eps:
        row = ds.meta.episodes[e["episode_index"]]
        assert (row["drive_id"], row["split"], row["segment"]) == (e["drive_id"], e["split"], e["segment"])
    val = LeRobotDataset("comma2k19-lerobot", root=out, episode_filter=lambda ep: ep["split"] == "val")
    n_val = sum(e["frames"] for e in eps if e["split"] == "val")
    assert len(val) == n_val == summary["frames_per_split"]["val"]


def test_cli_and_refuses_existing_output(converted, tmp_path, capsys):
    out = converted[2]
    main(["convert", "--src", str(out.parent / "src"), "--out", str(tmp_path / "o"), "--max-segments", "2"])
    assert json.loads(capsys.readouterr().out)["episodes"] == 2
    with pytest.raises(FileExistsError):
        convert(out.parent / "src", out)
