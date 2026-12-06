import re
import time
import urllib.error
import urllib.request
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

from src.masking import geometric_mask

# Zenodo records of the Monash/UEA/UCR regression archive (the files aeon downloads)
ZENODO = {"AppliancesEnergy": 18484626, "BeijingPM25Quality": 18484804}


def fetch(url, file, tries=5):
    """Download url to file, retrying with a growing wait: Zenodo sometimes answers 504."""
    for i in range(1, tries + 1):
        try:
            urllib.request.urlretrieve(url, file.with_suffix(".part"))
            return file.with_suffix(".part").rename(file)
        except urllib.error.URLError as e:
            if i == tries:
                raise
            print(f"{file.name}: {e}, retrying in {30 * i} s")
            time.sleep(30 * i)

def download(name, path="data"):
    """Fetch <path>/<name>/<name>_{TRAIN,TEST}.ts from Zenodo if they are missing."""
    folder = Path(path) / name
    folder.mkdir(parents=True, exist_ok=True)
    for split in ("TRAIN", "TEST"):
        file = folder / f"{name}_{split}.ts"
        if not file.exists():
            url = f"https://zenodo.org/api/records/{ZENODO[name]}/files/{file.name}/content"
            print("downloading", url)
            fetch(url, file)
    return folder

def read_ts(file):
    """.ts file -> X (N, m, w) ('?' = NaN; a list of (m, w_i) arrays if lengths differ), y as strings.
    Reads both layouts, 'v,v,..:v,v,..:target' and timestamped '(t,v),(t,v),..:..:target'.
    Our own parser: aeon 1.6.0 drops minus signs in timestamped files (regex \\d+\\.\\d+)."""
    pair = re.compile(r"\(([^,()]*),([^()]*)\)")              # (timestamp,value)
    X, y, timestamped = [], [], False
    with open(file, encoding="utf-8") as f:
        for line in f:
            line = line.strip().lower()
            if line.startswith("@timestamps"):
                timestamped = line.split()[1] == "true"
            if line.startswith("@data"):
                break
        for line in f:
            line = line.strip()
            if not line:
                continue
            series, target = line.rsplit(":", 1)
            if timestamped:                                    # timestamps contain ':' too
                channels = [[v for _, v in pair.findall(c)] for c in re.split(r"(?<=\)):(?=\()", series)]
            else:
                channels = [c.split(",") for c in series.split(":")]
            X.append(np.array([[np.nan if v.strip() == "?" else float(v) for v in c] for c in channels]))
            y.append(target.strip())
    return (np.stack(X) if len({x.shape for x in X}) == 1 else X), np.array(y)


def to_nwm(X):
    """read_ts output, (N, m, w) -> (N, w, m) array + real length of each sample."""
    if isinstance(X, np.ndarray):              # equal length: (N, m, w)
        N, m, w = X.shape
        return X.transpose(0, 2, 1), np.full(N, w)
    # unequal length: list of (m, w_i) arrays -> pad to the longest
    lengths = np.array([x.shape[1] for x in X])
    m, w_max = X[0].shape[0], lengths.max()
    out = np.zeros((len(X), w_max, m))
    for i, x in enumerate(X):
        out[i, :x.shape[1]] = x.T              # real values first, zeros after
    return out, lengths

def interpolate_missing(X, lengths):
    """Fill NaNs by linear interpolation along time, per sample and per variable, over real steps.
    Gaps at the edges take the nearest observed value. Same as the official code
    (pandas interpolate, method='linear', limit_direction='both').
    A variable with no observed value at all in a sample stays NaN; normalize() turns it into 0."""
    X = X.copy()
    t_all = np.arange(X.shape[1])
    for i in np.where(np.isnan(X).any(axis=(1, 2)))[0]:   # only samples that have NaNs
        t = t_all[:lengths[i]]
        for j in range(X.shape[2]):
            col = X[i, :lengths[i], j]                     # a view: writing to it writes to X
            miss = np.isnan(col)
            if miss.any() and not miss.all():
                col[miss] = np.interp(t[miss], t[~miss], col[~miss])
    return X

def load_dataset(name, task="regression", path="data", fill_missing=True):
    folder = download(name, path)
    data = {}
    for split in ("train", "test"):
        X, y = read_ts(folder / f"{name}_{split.upper()}.ts")
        X, lengths = to_nwm(X)
        if fill_missing:
            X = interpolate_missing(X, lengths)
        if task == "regression":
            y = y.astype(np.float32)
        data[split] = (X.astype(np.float32), y, lengths)
    return data

def train_val_split(n, val_ratio, split_seed=0):
    """Indices (train, val) holding out val_ratio of the n training samples. The split depends only on
    split_seed, not on the run's seed: every run and seed uses the same validation samples."""
    perm = np.random.default_rng(split_seed).permutation(n)
    n_val = round(val_ratio * n)
    return perm[n_val:], perm[:n_val]

def real_steps_mask(X, lengths):
    """(N, w) boolean: True where the time step is real, False where it's padding."""
    return np.arange(X.shape[1])[None, :] < lengths[:, None]

def fit_normalizer(X, lengths):
    mask = real_steps_mask(X, lengths)
    values = X[mask]                       # (all real steps, m)
    mean = np.nanmean(values, axis=0)      # one mean per variable: shape (m,)
    std = np.nanstd(values, axis=0) + 1e-8
    return mean, std

def normalize(X, lengths, mean, std):
    X = (X - mean) / std                   # broadcasts over the last axis (variables)
    X[np.isnan(X)] = 0                     # values still missing after interpolation -> the mean
    X[~real_steps_mask(X, lengths)] = 0    # put padding back to 0
    return X

class TSDataset(Dataset):
    def __init__(self, X, y, lengths):
        self.X = torch.tensor(X, dtype=torch.float32)          # (N, w, m)
        self.y = torch.tensor(y, dtype=torch.float32)          # (N,)
        self.mask = torch.tensor(real_steps_mask(X, lengths))  # (N, w) bool, True = real

    def __len__(self):
        return len(self.X)

    def __getitem__(self, i):
        return self.X[i], self.y[i], self.mask[i]

class PretrainDataset(Dataset):
    def __init__(self, X, lengths, r=0.15, lm=3, seed=None, fixed_masks=False):
        self.X = torch.tensor(X, dtype=torch.float32)
        self.pad = torch.tensor(real_steps_mask(X, lengths))
        self.r, self.lm = r, lm
        self.rng = np.random.default_rng(seed)   # seeded: the same masks on every run
        # fixed_masks: draw each sample's mask once, so every evaluation hides the same values.
        # Otherwise a new mask is drawn at each access (training; and the official code's evaluation).
        self.keep = torch.stack([self.new_mask() for _ in range(len(self.X))]) if fixed_masks else None

    def new_mask(self):
        w, m = self.X.shape[1:]
        return torch.tensor(geometric_mask(w, m, r=self.r, lm=self.lm, rng=self.rng))

    def __len__(self):
        return len(self.X)

    def __getitem__(self, i):
        x = self.X[i]
        keep = self.keep[i] if self.keep is not None else self.new_mask()
        x_masked = x * keep
        return x_masked, x, keep, self.pad[i]