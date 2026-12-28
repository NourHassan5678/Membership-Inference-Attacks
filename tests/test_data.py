"""The target splits can be extended without changing what already exists."""
import numpy as np

from src import data


def test_extending_splits_keeps_the_existing_ones(tmp_path, monkeypatch):
    full = data.load_splits()
    old = dict(full, target_members=full["target_members"][:3])
    monkeypatch.setattr(data, "SPLITS_PATH", tmp_path / "splits.npz")
    np.savez(data.SPLITS_PATH, **old)

    new = data.make_splits()

    assert len(new["target_members"]) == data.N_TARGET_SPLITS == 6
    for key in ("P", "R", "Z"):
        assert np.array_equal(new[key], old[key])
    assert np.array_equal(new["target_members"], full["target_members"])
    P = set(new["P"])
    for m in new["target_members"]:
        assert len(set(m)) == data.N_P // 2 and set(m) <= P
    assert len({m.tobytes() for m in new["target_members"]}) == 6
