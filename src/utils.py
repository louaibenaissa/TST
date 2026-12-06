import argparse, json, random
from pathlib import Path
import numpy as np
import torch
import yaml

def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

def get_device():
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")

def load_config(path):
    with open(path) as f:
        return yaml.safe_load(f)

def parse_args():
    """usage: python <script> config.yaml [--seed N]. --seed overrides the config's seed.
    The experiment's name is the config file's name (configs/beijingpm25/ft_all.yaml -> ft_all)."""
    p = argparse.ArgumentParser()
    p.add_argument("config")
    p.add_argument("--seed", type=int, help="overrides the config's seed")
    args = p.parse_args()
    cfg = load_config(args.config)
    if args.seed is not None:
        cfg["seed"] = args.seed
    cfg["experiment"] = Path(args.config).stem
    return args.config, cfg

def run_dir(cfg, experiment=None, root="runs"):
    """runs/<dataset>/<experiment>/seed<seed>/: one folder per run. Re-running a run overwrites it."""
    return Path(root) / cfg["dataset"] / (experiment or cfg["experiment"]) / f"seed{cfg['seed']}"

def make_optimizer(model, train_cfg):
    """optimizer: 'radam' (default, as in the official code) or 'adamw'.
    weight_decay (default 0): decoupled, AdamW-style, on weight matrices only (biases and
    BatchNorm parameters, the 1-D ones, are not decayed).
    encoder_lr (default: lr): separate lr for model.encoder, e.g. lower when fine-tuning."""
    lr = train_cfg["lr"]
    enc_lr = train_cfg.get("encoder_lr", lr)
    wd = train_cfg.get("weight_decay", 0.0)
    groups = {}
    for name, p in model.named_parameters():
        key = (enc_lr if name.startswith("encoder.") else lr, wd if p.ndim >= 2 else 0.0)
        groups.setdefault(key, []).append(p)
    param_groups = [{"params": ps, "lr": g_lr, "weight_decay": g_wd} for (g_lr, g_wd), ps in groups.items()]
    name = train_cfg.get("optimizer", "radam")
    if name == "radam":
        return torch.optim.RAdam(param_groups, lr=lr, decoupled_weight_decay=True)
    if name == "adamw":
        return torch.optim.AdamW(param_groups, lr=lr)
    raise ValueError(f"unknown optimizer: {name}")

def make_scheduler(optimizer, train_cfg):
    """Optional learning-rate schedule, stepped once per epoch. None (default) keeps the lr constant,
    as in the paper. 'cosine': decays each lr to min_lr over the whole run (train.epochs)."""
    name = train_cfg.get("scheduler")
    if name is None:
        return None
    if name == "cosine":
        return torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=train_cfg["epochs"],
                                                          eta_min=train_cfg.get("min_lr", 0.0))
    raise ValueError(f"unknown scheduler: {name}")

def current_lr(optimizer):
    return max(g["lr"] for g in optimizer.param_groups)

def save_results(out_dir, cfg, kind, metrics, history):
    """Writes <out_dir>/results.json: config, summary metrics and per-epoch history."""
    metrics = {k: (int(v) if "epoch" in k else float(v)) for k, v in metrics.items()}
    with open(Path(out_dir) / "results.json", "w") as f:
        json.dump({"experiment": cfg["experiment"], "kind": kind, "seed": cfg["seed"], "config": cfg,
                   "metrics": metrics, "history": history}, f, indent=1)
    print("results saved to", Path(out_dir) / "results.json")
