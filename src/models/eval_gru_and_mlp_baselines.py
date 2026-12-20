"""Strong Neural Baselines: Tabular MLP (nonlinear) & GRU (recurrent sequence model).

Trained on the EXACT same 288,000-step training split & evaluated on the exact same
57,600-step held-out validation split on the AMD Radeon 8060S GPU, extending Table 2.
"""

from __future__ import annotations

import json
from pathlib import Path
import numpy as np
from scipy.stats import mannwhitneyu
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

from src.models.eval_classical_baselines_and_stats import (
    evaluate_probs_spatial,
    load_flat_arrays,
)
from src.models.pretrain_pipeline import PretrainingTrajectoryDataset

STATS_OUT = Path("/home/liudeli/Documents/Paper/llmhumanagemt/data/processed/classical_baselines_and_stats.json")

PROJECT_ROOT = Path(__file__).resolve().parents[2]
TRAIN_JSONL = PROJECT_ROOT / "data" / "corpus" / "swarm_slm_pretrain_train.jsonl"
VAL_JSONL = PROJECT_ROOT / "data" / "corpus" / "swarm_slm_pretrain_val.jsonl"
VOCAB_PATH = PROJECT_ROOT / "data" / "corpus" / "vocab_en.json"
OUT_TABLE = PROJECT_ROOT / "docs" / "TABLE2_BASELINES_AND_STATS.md"


class TabularMLP(nn.Module):
    """Nonlinear single-step MLP baseline (zero temporal memory, zero mean-field)."""

    def __init__(self, vocab_size: int, d: int = 128, n_cls: int = 6) -> None:
        super().__init__()
        self.emb = nn.Embedding(vocab_size, 32)
        self.net = nn.Sequential(
            nn.Linear(32 + 4, d),
            nn.GELU(),
            nn.Linear(d, d),
            nn.GELU(),
            nn.Linear(d, n_cls),
        )

    def forward(self, tok: torch.Tensor, env: torch.Tensor) -> torch.Tensor:
        x = torch.cat([self.emb(tok).sum(dim=1), env], dim=-1)
        return self.net(x)


class GRUSequenceBaseline(nn.Module):
    """Recurrent GRU sequence baseline (temporal memory, zero spatial mean-field)."""

    def __init__(self, vocab_size: int, d: int = 128, n_cls: int = 6) -> None:
        super().__init__()
        self.emb = nn.Embedding(vocab_size, 64)
        self.env_proj = nn.Linear(4, 64)
        self.gru = nn.GRU(input_size=64, hidden_size=d, num_layers=2, batch_first=True, dropout=0.1)
        self.head = nn.Linear(d, n_cls)

    def forward(self, tok: torch.Tensor, env: torch.Tensor) -> torch.Tensor:
        x = self.emb(tok).sum(dim=2) + self.env_proj(env)
        h, _ = self.gru(x)
        return self.head(h)


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    vocab = json.loads(VOCAB_PATH.read_text(encoding="utf-8"))
    vocab_size = len(vocab["token_to_id"])

    train_ds = PretrainingTrajectoryDataset(TRAIN_JSONL)
    val_ds = PretrainingTrajectoryDataset(VAL_JSONL)
    tr_tok, tr_env, _, tr_tgt = load_flat_arrays(train_ds)
    va_tok, va_env, _, va_tgt = load_flat_arrays(val_ds)
    va_tgt_f = va_tgt.reshape(-1)

    # --- 1. Tabular MLP (nonlinear, no memory) ---
    print("[1/2] Training Tabular MLP baseline on GPU ...")
    mlp = TabularMLP(vocab_size).to(device)
    mlp_params = sum(p.numel() for p in mlp.parameters())
    opt_m = torch.optim.AdamW(mlp.parameters(), lr=3e-3, weight_decay=1e-4)
    tr_tok_f = torch.from_numpy(tr_tok.reshape(-1, 9))
    tr_env_f = torch.from_numpy(tr_env.reshape(-1, 4))
    tr_y_f = torch.from_numpy(tr_tgt.reshape(-1))
    n_tr = len(tr_y_f)
    for _ in range(8):
        perm = torch.randperm(n_tr)
        for s in range(0, n_tr, 4096):
            idx = perm[s : s + 4096]
            loss = F.cross_entropy(mlp(tr_tok_f[idx].to(device), tr_env_f[idx].to(device)), tr_y_f[idx].to(device))
            opt_m.zero_grad()
            loss.backward()
            opt_m.step()

    mlp.eval()
    with torch.no_grad():
        p_mlp = torch.softmax(
            mlp(torch.from_numpy(va_tok.reshape(-1, 9)).to(device), torch.from_numpy(va_env.reshape(-1, 4)).to(device)),
            dim=-1,
        ).cpu().numpy()
    m_mlp = evaluate_probs_spatial(p_mlp, va_tgt_f)
    print(f"  MLP ({mlp_params:,} params):", m_mlp)

    # --- 2. 2-Layer GRU Sequence Model (temporal memory, no mean-field) ---
    print("[2/2] Training 2-layer GRU sequence baseline on GPU ...")
    gru = GRUSequenceBaseline(vocab_size).to(device)
    gru_params = sum(p.numel() for p in gru.parameters())
    opt_g = torch.optim.AdamW(gru.parameters(), lr=2e-3, weight_decay=1e-4)
    tr_loader = DataLoader(train_ds, batch_size=64, shuffle=True)
    va_loader = DataLoader(val_ds, batch_size=64, shuffle=False)
    for _ in range(8):
        gru.train()
        for batch in tr_loader:
            logits = gru(batch["composite_token_ids"].to(device), batch["continuous_env"].to(device))
            loss = F.cross_entropy(logits.reshape(-1, 6), batch["target_spatial"].to(device).reshape(-1))
            opt_g.zero_grad()
            loss.backward()
            opt_g.step()

    gru.eval()
    p_gru_list = []
    with torch.no_grad():
        for batch in va_loader:
            logits = gru(batch["composite_token_ids"].to(device), batch["continuous_env"].to(device))
            p_gru_list.append(torch.softmax(logits, dim=-1).reshape(-1, 6).cpu().numpy())
    p_gru = np.concatenate(p_gru_list, axis=0)
    m_gru = evaluate_probs_spatial(p_gru, va_tgt_f)
    print(f"  GRU ({gru_params:,} params):", m_gru)

    # Update classical_baselines_and_stats.json & Table 2
    stats = json.loads(STATS_OUT.read_text(encoding="utf-8"))
    stats["models"]["tabular_mlp"] = {**m_mlp, "params": int(mlp_params)}
    stats["models"]["gru_2layer"] = {**m_gru, "params": int(gru_params)}
    STATS_OUT.write_text(json.dumps(stats, indent=2), encoding="utf-8")

    mm = stats["models"]["markov_1st_order"]
    ml = stats["models"]["multinomial_logreg"]
    ms = stats["models"]["swarm_slm_13m"]
    md = f"""# Table 2. Comprehensive Baselines: Statistical, Nonlinear, Recurrent & Swarm-SLM

> Evaluated on the identical strictly held-out validation split (**600 unseen 24h trajectories = 57,600 decision steps**; Active Top-2 excludes stationary `Stay`, $n = 27{{,}}212$).

| Model | Params | CE Loss (↓) | Top-1 (95% CI) | Active Top-2 (↑) | ECE (↓) | JSD (bits) | $W_1$ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 1st-Order Markov | 42 | {mm['ce_loss']:.4f} | {mm['top1_acc']*100:.1f}% ({mm['top1_ci95'][0]*100:.1f}–{mm['top1_ci95'][1]*100:.1f}) | {mm['active_top2_acc']*100:.2f}% | {mm['ece']:.4f} | {mm['jsd_bits']:.5f} | {mm['wasserstein_1']:.4f} |
| Multinomial LogReg | 378 | {ml['ce_loss']:.4f} | {ml['top1_acc']*100:.1f}% ({ml['top1_ci95'][0]*100:.1f}–{ml['top1_ci95'][1]*100:.1f}) | {ml['active_top2_acc']*100:.2f}% | {ml['ece']:.4f} | {ml['jsd_bits']:.5f} | {ml['wasserstein_1']:.4f} |
| Tabular MLP (no mem.) | {mlp_params:,} | {m_mlp['ce_loss']:.4f} | {m_mlp['top1_acc']*100:.1f}% ({m_mlp['top1_ci95'][0]*100:.1f}–{m_mlp['top1_ci95'][1]*100:.1f}) | {m_mlp['active_top2_acc']*100:.2f}% | {m_mlp['ece']:.4f} | {m_mlp['jsd_bits']:.5f} | {m_mlp['wasserstein_1']:.4f} |
| 2-Layer GRU (no MF) | {gru_params:,} | {m_gru['ce_loss']:.4f} | {m_gru['top1_acc']*100:.1f}% ({m_gru['top1_ci95'][0]*100:.1f}–{m_gru['top1_ci95'][1]*100:.1f}) | {m_gru['active_top2_acc']*100:.2f}% | {m_gru['ece']:.4f} | {m_gru['jsd_bits']:.5f} | {m_gru['wasserstein_1']:.4f} |
| **`Swarm-SLM` (MF)** | **13.38M** | **{ms['ce_loss']:.4f}** | **{ms['top1_acc']*100:.1f}% ({ms['top1_ci95'][0]*100:.1f}–{ms['top1_ci95'][1]*100:.1f})** | **{ms['active_top2_acc']*100:.2f}%** | **{ms['ece']:.4f}** | **{ms['jsd_bits']:.5f}** | **{ms['wasserstein_1']:.4f}** |
"""
    OUT_TABLE.write_text(md, encoding="utf-8")
    print(f"[TABLE 2 UPDATED] -> {OUT_TABLE}")


if __name__ == "__main__":
    main()
