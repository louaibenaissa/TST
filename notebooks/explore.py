import numpy as np
from aeon.datasets import load_regression
from torch.utils.data import DataLoader

from src.utils import load_config
from src.data import load_dataset, fit_normalizer, normalize, TSDataset
from src.model import InputEmbedding, BatchNormEncoderLayer, ModelConfig, TST

# 2a: raw aeon format (N, m, w)
X_train, y_train = load_regression("AppliancesEnergy", split="train", extract_path="data")
print("raw:", X_train.shape)

# 2b: our format (N, w, m)
d = load_dataset("AppliancesEnergy", "regression")
X, y, lengths = d["train"]
print("ours:", X.shape, lengths[:5])

# same values, just reordered?
print("transpose OK:", np.allclose(X[0, :, 3], X_train[0, 3, :]))

X_tr, _, len_tr = d["train"]
X_te, _, len_te = d["test"]
mean, std = fit_normalizer(X_tr, len_tr)
X_tr_n = normalize(X_tr, len_tr, mean, std)
X_te_n = normalize(X_te, len_te, mean, std)

print("train mean:", X_tr_n.mean(axis=(0, 1))[:4].round(3))
print("train std: ", X_tr_n.std(axis=(0, 1))[:4].round(3))
print("test mean: ", X_te_n.mean(axis=(0, 1))[:4].round(3))
print("test std:  ", X_te_n.std(axis=(0, 1))[:4].round(3))

_, y_tr, _ = d["train"]
train_ds = TSDataset(X_tr_n, y_tr, len_tr)
loader = DataLoader(train_ds, batch_size=32, shuffle=True)

xb, yb, mb = next(iter(loader))     # take one batch
print(xb.shape, yb.shape, mb.shape, mb.dtype)

emb = InputEmbedding(m=24, d_model =128, max_len=144)
print(f"embedding: {emb(xb).shape}")


layer = BatchNormEncoderLayer(d_model=128, n_heads=16, d_ff=256)
out = layer(emb(xb), mb)
print("layer:", out.shape)

cfg = load_config("configs/appliances.yaml")
print(ModelConfig(**cfg["model"]))

cfg = ModelConfig(**load_config("configs/appliances.yaml")["model"])
model = TST(cfg, m=24, max_len=144, n_out=1)

print("output:", model(xb, mb).shape)
print("params:", sum(p.numel() for p in model.parameters()))