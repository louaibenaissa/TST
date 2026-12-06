import math
import time

import numpy as np
import torch
from torch.utils.data import DataLoader

from src.utils import parse_args, set_seed, get_device, run_dir, make_optimizer, make_scheduler, current_lr, save_results
from src.data import load_dataset, PretrainDataset, normalize, fit_normalizer, train_val_split
from src.model import ModelConfig, TSTPretrain
from src.masking import masked_mse


# usage: python pretrain.py configs/<dataset>/<experiment>.yaml [--seed N]
# Saves runs/<dataset>/<experiment>/seed<N>/encoder.pt: the epoch with the best validation
# reconstruction if train.val_ratio > 0, otherwise the last epoch. Fine-tuning loads it (train.init_from).
config_path, cfg = parse_args()
tcfg = cfg["train"]
set_seed(cfg["seed"])
device = get_device()
out = run_dir(cfg)
out.mkdir(parents=True, exist_ok=True)
print("config:", config_path, "| seed:", cfg["seed"], "| device:", device, "| output:", out)

data = load_dataset(cfg["dataset"], cfg["task"])
X_tr, _, len_tr = data["train"]
X_ts, _, len_ts = data["test"]

# Official protocol (README): hold out part of the training set, and keep the epoch that
# reconstructs it best. Without val_ratio, the test set is only monitored and the last epoch is kept.
val_ratio = tcfg.get("val_ratio", 0)
if val_ratio > 0:
    tr, va = train_val_split(len(X_tr), val_ratio, tcfg.get("split_seed", 0))
    X_mon, len_mon = X_tr[va], len_tr[va]           # the monitored set is the held-out part
    X_tr, len_tr = X_tr[tr], len_tr[tr]
else:
    X_mon, len_mon = X_ts, len_ts
mon = "val" if val_ratio > 0 else "test"

mean, std = fit_normalizer(X_tr, len_tr)
X_tr = normalize(X_tr, len_tr, mean, std)
X_mon = normalize(X_mon, len_mon, mean, std)
bs = tcfg["batch_size"]
masking = cfg["masking"]                            # r, lm
# fixed_eval_masks: the monitored set hides the same values at every epoch, so its curve (and the best
# epoch) reflects the model only. Off by default, as in the official code (new masks at each evaluation).
train_loader = DataLoader(PretrainDataset(X_tr, len_tr, **masking, seed=cfg["seed"]), batch_size=bs, shuffle=True)
mon_loader = DataLoader(PretrainDataset(X_mon, len_mon, **masking, seed=cfg["seed"] + 1,
                                        fixed_masks=tcfg.get("fixed_eval_masks", False)), batch_size=bs)
model = TSTPretrain(ModelConfig(**cfg["model"]), m=X_tr.shape[2], max_len=X_tr.shape[1]).to(device)
print("train:", X_tr.shape, f"| {mon}:", X_mon.shape, "| parameters:", sum(p.numel() for p in model.parameters()))

optimizer = make_optimizer(model, tcfg)
scheduler = make_scheduler(optimizer, tcfg)          # None: constant lr
grad_clip = tcfg["grad_clip"]

def train_one_epoch(model, loader, optimizer):
    model.train()
    total_loss = 0
    for batch in loader:
        xb_masked, xb, keep, pad = (t.to(device) for t in batch)
        optimizer.zero_grad()
        loss = masked_mse(model(xb_masked, pad), xb, keep, pad)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=grad_clip)
        optimizer.step()
        total_loss += loss.item()
    return total_loss / len(loader)

def evaluate(model, loader):
    model.eval()
    total_loss = 0
    with torch.no_grad():
        for batch in loader:
            xb_masked, xb, keep, pad = (t.to(device) for t in batch)
            total_loss += masked_mse(model(xb_masked, pad), xb, keep, pad).item()
    return math.sqrt(total_loss / len(loader))


# RMSE on hidden values, in normalized units (not comparable with the regression RMSE)
history = {"lr": [], "train_rmse": [], f"{mon}_rmse": []}
epochs = tcfg["epochs"]
t0 = time.time()
for epoch in range(epochs):
    history["lr"].append(current_lr(optimizer))                 # lr used during this epoch
    history["train_rmse"].append(math.sqrt(train_one_epoch(model, train_loader, optimizer)))
    history[f"{mon}_rmse"].append(evaluate(model, mon_loader))
    if scheduler is not None:
        scheduler.step()
    if val_ratio > 0 and history["val_rmse"][-1] == min(history["val_rmse"]):
        torch.save(model.encoder.state_dict(), out / "encoder.pt")
    if epoch % max(1, epochs // 10) == 0 or epoch == epochs - 1:
        print(f"Epoch {epoch}, train_rmse {history['train_rmse'][-1]:.4f}, {mon}_rmse {history[f'{mon}_rmse'][-1]:.4f}"
              f" | lr {history['lr'][-1]:.2e} | {time.time() - t0:.0f}s")
if val_ratio == 0:
    torch.save(model.encoder.state_dict(), out / "encoder.pt")

m = np.array(history[f"{mon}_rmse"])
metrics = {f"{mon}_final": m[-1], f"{mon}_best": m.min(), "best_epoch": int(m.argmin()),
           "train_last10": np.mean(history["train_rmse"][-10:]),
           "selected_epoch": int(m.argmin()) if val_ratio > 0 else epochs - 1}
print(f"pretrain: {mon}_rmse final {m[-1]:.4f} | best {m.min():.4f} (epoch {m.argmin()}) | "
      f"encoder.pt = epoch {metrics['selected_epoch']}")
save_results(out, cfg, "pretrain", metrics, history)
