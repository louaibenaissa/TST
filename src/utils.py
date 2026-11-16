import random, json, time
from pathlib import Path
import numpy as np
import torch
import yaml

def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

def load_config(path):
    with open(path) as f:
        return yaml.safe_load(f)

def save_results(config, metrics, out_dir="results"):
    Path(out_dir).mkdir(exist_ok=True)
    name = f"{config['dataset']}_seed{config['seed']}_{time.strftime('%Y%m%d-%H%M%S')}.json"
    with open(Path(out_dir) / name, "w") as f:
        json.dump({"config": config, "metrics": metrics}, f, indent=2)