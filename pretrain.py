import math

import torch 
import torch.nn as nn 
import torch.nn.functional as F
from torch.utils.data import DataLoader

from src.utils import load_config, set_seed, save_results 
from src.data import load_dataset, PretrainDataset, normalize, fit_normalizer
from src.model import ModelConfig, TSTPretrain
from src.masking import masked_mse


cfg = load_config("configs/appliances_pretrain.yaml")
model_cfg = ModelConfig(**cfg["model"]) 
set_seed(cfg["seed"])

data = load_dataset(cfg["dataset"], cfg["task"])
X_tr, y_tr, len_tr = data["train"]
X_ts, y_ts, len_ts = data["test"]

mean, std = fit_normalizer(X_tr, len_tr)
X_tr = normalize(X_tr, len_tr, mean, std)
X_ts = normalize(X_ts, len_ts, mean, std)
bs = cfg["train"]["batch_size"]
train_loader = DataLoader(PretrainDataset(X_tr, len_tr), batch_size=bs, shuffle=True)
test_loader = DataLoader(PretrainDataset(X_ts, len_ts), batch_size=bs)
model = TSTPretrain(model_cfg, m = X_tr.shape[2], max_len = X_tr.shape[1])

optimizer = torch.optim.RAdam(model.parameters(), lr=cfg["train"]["lr"])

def train_one_epoch(model, loader, optimizer):
    model.train()
    total_loss = 0
    for xb_masked, xb, keep, pad in loader :
        optimizer.zero_grad()
        pred = model(xb_masked, pad)
        loss = masked_mse(pred, xb, keep, pad)
        loss.backward()
        optimizer.step()
        total_loss += loss.item()
    return total_loss /  len(loader)

def evaluate(model, loader):
    model.eval()
    with torch.no_grad() : 
        total_loss = 0
        for xb_masked, xb, keep, pad in loader :
            pred = model(xb_masked, pad)
            total_loss += masked_mse(pred, xb, keep, pad).item()
        return math.sqrt(total_loss/len(loader))


for epoch in range(cfg["train"]["epochs"]):
    loss = train_one_epoch(model, train_loader, optimizer)
    rmse = evaluate(model, test_loader)
    if epoch%10 ==0 :
        print(f"Epoch {epoch}, training_loss : {math.sqrt(loss)}, rmse : {rmse}")
torch.save(model.encoder.state_dict(), "results/encoder_appliances.pt")
save_results(cfg, {"test_rmse": rmse})