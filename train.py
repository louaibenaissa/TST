import math
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

from src.utils import parse_args, set_seed, get_device, run_dir, make_optimizer, make_scheduler, current_lr, save_results
from src.data import load_dataset, TSDataset, normalize, fit_normalizer, train_val_split
from src.model import ModelConfig, TST


# usage: python train.py configs/<dataset>/<experiment>.yaml [--seed N]
# Supervised from scratch, or fine-tuning if train.init_from names a pre-training experiment
# (its encoder for the same seed: runs/<dataset>/<init_from>/seed<N>/encoder.pt).
# With train.val_ratio > 0, part of the training set is held out and the epoch with the best validation
# RMSE is selected (honest protocol); test RMSE is still recorded at every epoch, for the paper's protocol.
config_path, cfg = parse_args()
tcfg = cfg["train"]
set_seed(cfg["seed"])
device = get_device()
out = run_dir(cfg)
out.mkdir(parents=True, exist_ok=True)
print("config:", config_path, "| seed:", cfg["seed"], "| device:", device, "| output:", out)

data = load_dataset(cfg["dataset"], cfg["task"])
X_tr, y_tr, len_tr = data["train"]
X_ts, y_ts, len_ts = data["test"]
val_ratio = tcfg.get("val_ratio", 0)
if val_ratio > 0:
    tr, va = train_val_split(len(X_tr), val_ratio, tcfg.get("split_seed", 0))
    X_va, y_va, len_va = X_tr[va], y_tr[va], len_tr[va]
    X_tr, y_tr, len_tr = X_tr[tr], y_tr[tr], len_tr[tr]

mean, std = fit_normalizer(X_tr, len_tr)
X_tr = normalize(X_tr, len_tr, mean, std)
X_ts = normalize(X_ts, len_ts, mean, std)
bs = tcfg["batch_size"]
train_loader = DataLoader(TSDataset(X_tr, y_tr, len_tr), batch_size=bs, shuffle=True)
test_loader = DataLoader(TSDataset(X_ts, y_ts, len_ts), batch_size=bs)
if val_ratio > 0:
    X_va = normalize(X_va, len_va, mean, std)
    val_loader = DataLoader(TSDataset(X_va, y_va, len_va), batch_size=bs)
model = TST(ModelConfig(**cfg["model"]), m=X_tr.shape[2], max_len=X_tr.shape[1], n_out=1).to(device)
print("train:", X_tr.shape, "| val:", X_va.shape if val_ratio > 0 else None, "| test:", X_ts.shape,
      "| parameters:", sum(p.numel() for p in model.parameters()))

# fine-tuning: start from a pre-trained encoder (the model config must match the pre-training one;
# dropout may differ, it has no weights)
init_from = tcfg.get("init_from")
if init_from:
    enc_path = run_dir(cfg, experiment=init_from) / "encoder.pt"
    model.encoder.load_state_dict(torch.load(enc_path, map_location=device))
    print("encoder initialized from", enc_path)
kind = "finetune" if init_from else "supervised"

optimizer = make_optimizer(model, tcfg)
scheduler = make_scheduler(optimizer, tcfg)          # None: constant lr
loss_fn = nn.MSELoss()
grad_clip = tcfg["grad_clip"]

def train_one_epoch(model, loader, optimizer, loss_fn):
    model.train()
    total_loss = 0
    for xb, yb, mb in loader:
        xb, yb, mb = xb.to(device), yb.to(device), mb.to(device)
        optimizer.zero_grad()
        loss = loss_fn(model(xb, mb).squeeze(-1), yb)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=grad_clip)
        optimizer.step()
        total_loss += loss.item()
    return total_loss / len(loader)

def evaluate(model, loader):
    """RMSE over the whole set (not a mean of per-batch RMSEs)."""
    model.eval()
    predictions, targets = [], []
    with torch.no_grad():
        for xb, yb, mb in loader:
            predictions.append(model(xb.to(device), mb.to(device)).squeeze(-1).cpu())
            targets.append(yb)
    return torch.sqrt(F.mse_loss(torch.cat(predictions), torch.cat(targets))).item()


history = {"lr": [], "train_rmse": [], "test_rmse": []}
if val_ratio > 0:
    history["val_rmse"] = []
epochs = tcfg["epochs"]
t0 = time.time()
for epoch in range(epochs):
    history["lr"].append(current_lr(optimizer))                 # lr used during this epoch
    history["train_rmse"].append(math.sqrt(train_one_epoch(model, train_loader, optimizer, loss_fn)))
    history["test_rmse"].append(evaluate(model, test_loader))
    if val_ratio > 0:
        history["val_rmse"].append(evaluate(model, val_loader))
        if history["val_rmse"][-1] == min(history["val_rmse"]):
            torch.save(model.state_dict(), out / "model.pt")    # the val-selected model
    if scheduler is not None:
        scheduler.step()
    if epoch % max(1, epochs // 10) == 0 or epoch == epochs - 1:
        val = f", val_rmse {history['val_rmse'][-1]:.4f}" if val_ratio > 0 else ""
        print(f"Epoch {epoch}, train_rmse {history['train_rmse'][-1]:.4f}{val}, test_rmse {history['test_rmse'][-1]:.4f}"
              f" | lr {history['lr'][-1]:.2e} | {time.time() - t0:.0f}s")
if val_ratio == 0:
    torch.save(model.state_dict(), out / "model.pt")

t = np.array(history["test_rmse"])
metrics = {"test_final": t[-1], "test_last5": t[-5:].mean(), "test_best": t.min(), "test_best_epoch": int(t.argmin())}
if val_ratio > 0:
    v = np.array(history["val_rmse"])
    e = int(v.argmin())
    metrics.update({"val_best": v[e], "best_val_epoch": e, "test_at_best_val": t[e]})
    print(f"{kind}: test RMSE at the best-val epoch {t[e]:.4f} (epoch {e}) | final {t[-1]:.4f} | "
          f"best test {t.min():.4f} (epoch {t.argmin()})")
else:
    print(f"{kind}: final test RMSE {t[-1]:.4f} | best test {t.min():.4f} (epoch {t.argmin()})")
save_results(out, cfg, kind, metrics, history)
