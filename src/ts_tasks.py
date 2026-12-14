"""Load the numeric, untimestamped .ts splits used by the classification runs."""

from pathlib import Path
from zipfile import ZipFile

import torch
from torch.nn.utils.rnn import pad_sequence

from .data import DATA_DIR

DATASETS = {"character_trajectories": "CharacterTrajectories", "two_patterns": "TwoPatterns"}


def _read_split(archive, filename):
    member = next((path for path in archive.namelist()
                   if Path(path).name.lower() == filename.lower()), None)
    if member is None:
        raise ValueError(f"{archive.filename} does not contain {filename}")
    sequences, labels = [], []
    with archive.open(member) as stream:
        for raw in stream:
            if raw.strip().lower() == b"@data":
                break
        for raw in stream:
            line = raw.decode("utf-8").strip()
            if not line or line.startswith("#"):
                continue
            *channels, label = line.split(":")
            if not channels or not label:
                raise ValueError(f"Expected labeled numeric sequences in {filename}")
            values = [[float(v) for v in channel.split(",")] for channel in channels]
            sequences.append(torch.tensor(values, dtype=torch.float32).T)
            labels.append(label.strip())
    if not sequences:
        raise ValueError(f"No sequences found after @data in {filename}")
    return sequences, labels


def _pad(sequences, chunk):
    lengths = torch.tensor([len(s) for s in sequences])
    x = pad_sequence(sequences, batch_first=True)
    return torch.nn.functional.pad(x, (0, 0, 0, -x.shape[1] % chunk)), lengths


def load_ts_dataset(name, chunk=64):
    """Fit channel statistics on unpadded training observations only."""
    dataset = DATASETS[name]
    path = DATA_DIR / f"{dataset}.zip"
    if not path.is_file():
        raise FileNotFoundError(
            f"Expected {path}. Set STEP2_DATA_DIR to the directory containing the archive.")
    with ZipFile(path) as archive:
        train, train_labels = _read_split(archive, f"{dataset}_TRAIN.ts")
        test, test_labels = _read_split(archive, f"{dataset}_TEST.ts")

    labels = {label: i for i, label in enumerate(sorted(set(train_labels)))}
    std, mean = torch.std_mean(torch.cat(train), dim=0, unbiased=False)
    std = std.clamp_min(1e-8)
    xtr, ltr = _pad([(x - mean) / std for x in train], chunk)
    xte, lte = _pad([(x - mean) / std for x in test], chunk)
    return dict(name=name, x_train=xtr, len_train=ltr, x_test=xte, len_test=lte,
                y_train=torch.tensor([labels[y] for y in train_labels]),
                y_test=torch.tensor([labels[y] for y in test_labels]),
                channels=xtr.shape[-1], classes=len(labels))
