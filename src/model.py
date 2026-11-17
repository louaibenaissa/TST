from dataclasses import dataclass 

import math
import torch
import torch.nn as nn

class InputEmbedding(nn.Module): 
    def __init__(self, m, d_model, max_len, dropout=0.1, scale_embedding=True):
        super().__init__()
        self.d_model = d_model
        self.project = nn.Linear(m, d_model)
        self.pos = nn.Parameter(torch.empty(max_len, d_model))
        nn.init.uniform_(self.pos, -0.02, 0.02)
        self.dropout = nn.Dropout(dropout)
        self.scale_embedding = scale_embedding

    def forward(self, x): #x : (batch, w, m)
        if self.scale_embedding :
            u = self.project(x) * math.sqrt(self.d_model)
        else : 
            u = self.project(x)
        u = u + self.pos[:x.size(1)]
        return self.dropout(u)


class BatchNormEncoderLayer(nn.Module): 
    def __init__(self, d_model, n_heads, d_ff, dropout=0.1):
        super().__init__()
        self.attn = nn.MultiheadAttention(d_model, n_heads, dropout=dropout, batch_first=True)
        self.ff = nn.Sequential(nn.Linear(d_model, d_ff), nn.GELU(), nn.Dropout(dropout), nn.Linear(d_ff, d_model))
        self.norm1 = nn.BatchNorm1d(d_model)
        self.norm2 = nn.BatchNorm1d(d_model)

        self.dropout1 = nn.Dropout(dropout)
        self.dropout2 = nn.Dropout(dropout)

    def bn(self, norm, x):
        return norm(x.transpose(1,2)).transpose(1,2)

    def forward(self, x, mask):
        a, _ = self.attn(x, x, x, key_padding_mask=~mask)
        x = self.bn(self.norm1,x + self.dropout1(a))
        x = self.bn(self.norm2,x + self.dropout2(self.ff(x)))
        return x

@dataclass
class ModelConfig:
    d_model: int = 128
    n_heads: int = 16
    d_ff: int = 256
    dropout: float = 0.1
    scale_embedding: bool = True

    n_layers: int = 3
    name: str = "TST"


class TSTEncoder(nn.Module):  
    def __init__(self, cfg: ModelConfig, m: int, max_len: int):
        super().__init__()
        self.embedding = InputEmbedding(m, cfg.d_model, max_len, cfg.dropout, cfg.scale_embedding)
        self.layers = nn.ModuleList([BatchNormEncoderLayer(cfg.d_model, cfg.n_heads, cfg.d_ff, cfg.dropout) for _ in range(cfg.n_layers)])
        self.gelu = nn.GELU()
        self.dropout = nn.Dropout(cfg.dropout)

    def forward(self, x: torch.Tensor, mask):
        embedding = self.embedding(x)
        for layer in self.layers :
            embedding = layer(embedding, mask)

        embedding = self.dropout(self.gelu(embedding))
        return embedding

class TSTPretrain(nn.Module):
    def __init__(self, cfg: ModelConfig, m: int, max_len: int):
        super().__init__()
        self.encoder = TSTEncoder(cfg, m, max_len)
        self.recon_head = nn.Linear(cfg.d_model, m)

    def forward(self, x:torch.Tensor, mask):
        embedding = self.encoder(x, mask)
        output = self.recon_head(embedding)
        return output




class TST(nn.Module): 
    def __init__(self, cfg: ModelConfig, m: int, max_len: int, n_out: int):
        super().__init__()
        self.encoder = TSTEncoder(cfg, m, max_len)
        self.out_project = nn.Linear(cfg.d_model*max_len, n_out)

    def forward(self, x: torch.Tensor, mask):
        embedding = self.encoder(x,mask)
        embedding = embedding * mask.unsqueeze(-1).float()
        embedding = embedding.reshape(embedding.size(0), -1)
        out = self.out_project(embedding)
        return out 


        

    




