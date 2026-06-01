"""
Math-specialized Sparse MoE
Source: https://github.com/wolfecameron/nanoMoE/blob/master/model.py
"""
"""
Sparse Mixture-of-Experts Transformer - Fixed with reshape instead of view
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from dataclasses import dataclass

@dataclass
class MoEConfig:
    block_size: int = 128
    vocab_size: int = 10000
    n_layer: int = 4
    n_head: int = 4
    n_embd: int = 256
    dropout: float = 0.1
    n_experts: int = 4
    top_k: int = 2

class LayerNorm(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.bias = nn.Parameter(torch.zeros(dim))
    
    def forward(self, x):
        return F.layer_norm(x, x.shape[-1:], self.weight, self.bias)

class Attention(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.n_head = config.n_head
        self.n_embd = config.n_embd
        self.head_dim = config.n_embd // config.n_head
        
        self.query = nn.Linear(config.n_embd, config.n_embd, bias=False)
        self.key = nn.Linear(config.n_embd, config.n_embd, bias=False)
        self.value = nn.Linear(config.n_embd, config.n_embd, bias=False)
        self.proj = nn.Linear(config.n_embd, config.n_embd, bias=False)
        self.dropout = nn.Dropout(config.dropout)
        
        self.register_buffer("mask", torch.tril(torch.ones(config.block_size, config.block_size)))
    
    def forward(self, x):
        B, T, C = x.shape
        
        q = self.query(x).reshape(B, T, self.n_head, self.head_dim).transpose(1, 2)
        k = self.key(x).reshape(B, T, self.n_head, self.head_dim).transpose(1, 2)
        v = self.value(x).reshape(B, T, self.n_head, self.head_dim).transpose(1, 2)
        
        att = (q @ k.transpose(-2, -1)) / math.sqrt(self.head_dim)
        att = att.masked_fill(self.mask[:T, :T] == 0, float('-inf'))
        att = F.softmax(att, dim=-1)
        att = self.dropout(att)
        
        y = (att @ v).transpose(1, 2).contiguous().reshape(B, T, C)
        y = self.dropout(self.proj(y))
        return y

class Expert(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.fc1 = nn.Linear(config.n_embd, 4 * config.n_embd)
        self.fc2 = nn.Linear(4 * config.n_embd, config.n_embd)
        self.dropout = nn.Dropout(config.dropout)
        self.gelu = nn.GELU()
    
    def forward(self, x):
        x = self.fc1(x)
        x = self.gelu(x)
        x = self.fc2(x)
        x = self.dropout(x)
        return x

class SparseMoELayer(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.n_experts = config.n_experts
        self.top_k = config.top_k
        
        self.gate = nn.Linear(config.n_embd, config.n_experts, bias=False)
        self.experts = nn.ModuleList([Expert(config) for _ in range(config.n_experts)])
        self.load_balance_coef = 0.01
    
    def forward(self, x):
        B, T, D = x.shape
        
        logits = self.gate(x)
        top_k_values, top_k_indices = torch.topk(logits, self.top_k, dim=-1)
        
        routing_weights = torch.zeros_like(logits)
        routing_weights.scatter_(-1, top_k_indices, F.softmax(top_k_values, dim=-1))
        
        x_flat = x.reshape(B * T, D)
        routing_flat = routing_weights.reshape(B * T, self.n_experts)
        y_flat = torch.zeros_like(x_flat)
        
        expert_usage = torch.zeros(self.n_experts, device=x.device)
        
        for expert_idx in range(self.n_experts):
            mask = routing_flat[:, expert_idx] > 0
            if mask.any():
                expert_input = x_flat[mask]
                expert_weight = routing_flat[mask, expert_idx].unsqueeze(-1)
                expert_output = self.experts[expert_idx](expert_input)
                y_flat[mask] += expert_output * expert_weight
                expert_usage[expert_idx] = mask.sum().float()
        
        total_tokens = B * T
        f_i = expert_usage / total_tokens
        p_i = routing_flat.mean(dim=0)
        self._balance_loss = self.load_balance_coef * (self.n_experts * (f_i * p_i).sum())
        
        return y_flat.reshape(B, T, D)
    
    def get_balance_loss(self):
        return getattr(self, '_balance_loss', torch.tensor(0.0))

class MoEBlock(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.ln1 = LayerNorm(config.n_embd)
        self.attn = Attention(config)
        self.ln2 = LayerNorm(config.n_embd)
        self.moe = SparseMoELayer(config)
    
    def forward(self, x):
        x = x + self.attn(self.ln1(x))
        x = x + self.moe(self.ln2(x))
        return x
    
    def get_balance_loss(self):
        return self.moe.get_balance_loss()

class SparseMoETransformer(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        
        self.token_embedding = nn.Embedding(config.vocab_size, config.n_embd)
        self.position_embedding = nn.Embedding(config.block_size, config.n_embd)
        self.dropout = nn.Dropout(config.dropout)
        
        self.blocks = nn.ModuleList([MoEBlock(config) for _ in range(config.n_layer)])
        self.ln_f = LayerNorm(config.n_embd)
        self.lm_head = nn.Linear(config.n_embd, config.vocab_size, bias=False)
        
        self.token_embedding.weight = self.lm_head.weight
        self._init_weights()
    
    def _init_weights(self):
        for p in self.parameters():
            if p.dim() > 1:
                torch.nn.init.normal_(p, mean=0.0, std=0.02)
    
    def forward(self, idx, targets=None):
        B, T = idx.shape
        pos = torch.arange(0, T, dtype=torch.long, device=idx.device)
        
        tok_emb = self.token_embedding(idx)
        pos_emb = self.position_embedding(pos)
        x = self.dropout(tok_emb + pos_emb)
        
        total_balance_loss = 0.0
        for block in self.blocks:
            x = block(x)
            total_balance_loss += block.get_balance_loss()
        
        x = self.ln_f(x)
        logits = self.lm_head(x)
        
        loss = None
        if targets is not None:
            # FIXED: Use reshape instead of view
            ce_loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), targets.reshape(-1))
            loss = ce_loss + total_balance_loss
        
        return logits, loss
    
    @torch.no_grad()
    def generate(self, idx, max_new_tokens=20, temperature=1.0):
        self.eval()
        for _ in range(max_new_tokens):
            idx_cond = idx[:, -self.config.block_size:]
            logits, _ = self(idx_cond)
            logits = logits[:, -1, :] / temperature
            probs = F.softmax(logits, dim=-1)
            idx_next = torch.multinomial(probs, num_samples=1)
            idx = torch.cat((idx, idx_next), dim=1)
        return idx
    
    def get_num_params(self):
        return sum(p.numel() for p in self.parameters())
    
    def get_active_params(self):
        total = 0
        for block in self.blocks:
            expert_params = sum(p.numel() for p in block.moe.experts[0].parameters())
            total += self.config.top_k * expert_params
            total += sum(p.numel() for p in block.moe.gate.parameters())
        return total