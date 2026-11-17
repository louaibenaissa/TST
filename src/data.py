from aeon.datasets import load_regression, load_classification
import numpy as np
import torch

from torch.utils.data import Dataset
from src.masking import geometric_mask


def to_nwm(X):
    """aeon format -> (N, w, m) array + real length of each sample."""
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

def load_dataset(name, task, path="data"):
    loader = load_regression if task == "regression" else load_classification
    data = {}
    for split in ("train", "test"):
        X, y = loader(name, split=split, extract_path=path)
        X, lengths = to_nwm(X)
        data[split] = (X.astype(np.float32), y, lengths)
    return data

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
    def __init__(self, X, y, lengths, r=0.15, lm=3):
        self.X = torch.tensor(X, dtype=torch.float32)
        self.pad = torch.tensor(real_steps_mask(X, lengths))
        self.r, self.lm = r, lm 

    def __len__(self):
        return len(self.X)

    def __getitem__(self, i):
        x = self.X[i]
        keep = torch.tensor(geometric_mask(*x.shape, r=self.r, lm=self.lm))
        x_masked = x * keep 
        return x_masked, x, keep, self.pad[i]