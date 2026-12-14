"""Test the .ts archive reader without downloading the full datasets."""

from zipfile import ZipFile

import torch

from src import ts_tasks


def test_channel_scaling_and_variable_lengths(tmp_path, monkeypatch):
    monkeypatch.setattr(ts_tasks, "DATA_DIR", tmp_path)
    with ZipFile(tmp_path / "CharacterTrajectories.zip", "w") as archive:
        for split, rows in [("TRAIN", "1,3:5,5:b\n1:5:a"), ("TEST", "7,8,9:5,5,5:a")]:
            archive.writestr(f"data/CharacterTrajectories_{split}.ts",
                             f"@timestamps false\n@data\n{rows}\n")
    data = ts_tasks.load_ts_dataset("character_trajectories", chunk=4)
    assert data["x_train"].shape == (2, 4, 2)
    assert data["len_train"].tolist() == [2, 1]
    assert data["len_test"].tolist() == [3]
    assert data["y_train"].tolist() == [1, 0]
    assert data["y_test"].tolist() == [0]
    assert data["x_train"][1, 1:].count_nonzero() == 0
    assert data["x_test"][0, 3].count_nonzero() == 0
    assert data["x_train"][..., 1].count_nonzero() == 0
    train = torch.tensor([1., 3., 1.])
    expected = (7 - train.mean()) / train.std(unbiased=False)
    torch.testing.assert_close(data["x_test"][0, 0, 0], expected)
