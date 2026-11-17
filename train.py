import math

import torch 
import torch.nn as nn 
import torch.nn.functional as F
from torch.utils.data import DataLoader

from src.utils import load_config, set_seed, save_results 
from src.data import load_dataset, TSDataset, normalize, fit_normalizer
from src.model import ModelConfig, TST



cfg = load_config("configs/appliances.yaml")
model_cfg = ModelConfig(**cfg["model"]) 
set_seed(cfg["seed"])

data = load_dataset(cfg["dataset"], cfg["task"])
X_tr, y_tr, len_tr = data["train"]
X_ts, y_ts, len_ts = data["test"]

mean, std = fit_normalizer(X_tr, len_tr)
X_tr = normalize(X_tr, len_tr, mean, std)
X_ts = normalize(X_ts, len_ts, mean, std)
bs = cfg["train"]["batch_size"]
train_loader = DataLoader(TSDataset(X_tr, y_tr, len_tr), batch_size=bs, shuffle=True)
test_loader = DataLoader(TSDataset(X_ts, y_ts, len_ts), batch_size=bs)
model = TST(model_cfg, m = X_tr.shape[2], max_len = X_tr.shape[1], n_out=1)

optimizer = torch.optim.RAdam(model.parameters(), lr=cfg["train"]["lr"])
loss_fn = nn.MSELoss()

def train_one_epoch(model, loader, optimizer, loss_fn):
    model.train()
    total_loss = 0
    for xb, yb, mb in loader :
        optimizer.zero_grad()
        yb_hat = model(xb, mb).squeeze(-1)
        loss = loss_fn(yb_hat, yb)
        loss.backward()
        optimizer.step()
        total_loss += loss.item()
    return total_loss /  len(loader)

def evaluate(model, loader):
    model.eval()
    with torch.no_grad() : 
        predictions, targets = [], []
        for xb, yb, mb in loader :
            targets.append(yb)
            yb_hat = model(xb, mb).squeeze(-1)
            predictions.append(yb_hat)
        predictions, targets = torch.cat(predictions), torch.cat(targets)
        rmse = torch.sqrt(F.mse_loss(predictions, targets))
        return rmse.item()
for epoch in range(cfg["train"]["epochs"]):
    loss = train_one_epoch(model, train_loader, optimizer, loss_fn)
    rmse = evaluate(model, test_loader)
    if epoch%10 ==0 :
        print(f"Epoch {epoch}, training_loss : {math.sqrt(loss)}, rmse : {rmse}")

save_results(cfg, {"test_rmse": rmse})


