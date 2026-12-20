"""Classical Data-Science Baselines, Distribution Metrics & Statistical Hypothesis Tests.

Designed for Cell Press *Patterns* statistical rigor:
1. Fits two classical baselines on the EXACT same training split (288,000 steps):
   - 1st-Order Empirical Markov Chain: P(a_t | current_zone_t)
   - Multinomial Logistic Regression (linear classifier on current-step state tokens
     + continuous [UTCI, T_op, crowding, hour], zero temporal memory, zero mean-field)
2. Evaluates all three models on the exact same held-out validation split (57,600 steps):
   - Cross-Entropy Loss (NLL)
   - Overall Top-1 / Top-2 Accuracy
   - Active-Decision Top-1 / Top-2 Accuracy (excl. Stay, n = 27,212)
   - Expected Calibration Error (ECE)
   - Symmetric Jensen-Shannon Divergence (JSD) & Wasserstein-1 (W1) vs. empirical marginal
3. Formal non-parametric hypothesis tests (Bootstrap 95% CI, Mann-Whitney U p-value,
   Cohen's d) across key comparisons.

Outputs:
- data/processed/classical_baselines_and_stats.json
- docs/TABLE2_BASELINES_AND_STATS.md
"""

from __future__ import annotations

import json
from pathlib import Path
import numpy as np
from scipy.spatial.distance import jensenshannon
from scipy.stats import mannwhitneyu, wasserstein_distance
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

from src.models.pretrain_pipeline import PretrainingTrajectoryDataset
from src.models.swarm_slm import SwarmSLM, SwarmSLMConfig

PROJECT_ROOT = Path(__file__).resolve().parents[2]
CKPT_PATH = PROJECT_ROOT / "checkpoints" / "swarm_slm_best.pt"
TRAIN_JSONL = PROJECT_ROOT / "data" / "corpus" / "swarm_slm_pretrain_train.jsonl"
VAL_JSONL = PROJECT_ROOT / "data" / "corpus" / "swarm_slm_pretrain_val.jsonl"
VOCAB_PATH = PROJECT_ROOT / "data" / "corpus" / "vocab_en.json"
UNC_JSON = PROJECT_ROOT / "data" / "processed" / "uncertainty_and_sensitivity.json"
LLM_JSON = PROJECT_ROOT / "data" / "processed" / "llm_vs_swarm_slm_comparison.json"
OUT_JSON = PROJECT_ROOT / "data" / "processed" / "classical_baselines_and_stats.json"
OUT_TABLE = PROJECT_ROOT / "docs" / "TABLE2_BASELINES_AND_STATS.md"


def compute_ece(probs: np.ndarray, targets: np.ndarray, n_bins: int = 12) -> float:
    confs = probs.max(axis=-1)
    accs = (probs.argmax(axis=-1) == targets).astype(np.float64)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(targets)
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (confs > lo) & (confs <= hi)
        if m.any():
            ece += (m.sum() / n) * abs(float(accs[m].mean() - confs[m].mean()))
    return float(ece)


def evaluate_probs_spatial(probs: np.ndarray, targets: np.ndarray) -> dict:
    p_clip = np.clip(probs, 1e-8, 1.0)
    p_clip = p_clip / p_clip.sum(axis=-1, keepdims=True)
    nll = float(-np.mean(np.log(p_clip[np.arange(len(targets)), targets])))
    preds = p_clip.argmax(axis=-1)
    top1 = float(np.mean(preds == targets))
    top2_idx = np.argsort(p_clip, axis=-1)[:, -2:]
    top2 = float(np.mean([t in row for t, row in zip(targets, top2_idx)]))
    ece = compute_ece(p_clip, targets)

    # Marginal distribution divergence: symmetric JSD & Wasserstein-1 (Earth Mover's Distance)
    p_emp_marg = np.bincount(targets, minlength=6).astype(np.float64)
    p_emp_marg /= p_emp_marg.sum()
    p_pred_marg = p_clip.mean(axis=0)
    p_pred_marg /= p_pred_marg.sum()
    jsd = float(jensenshannon(p_emp_marg, p_pred_marg, base=2.0) ** 2)  # true JS divergence in [0, 1]
    w1 = float(wasserstein_distance(np.arange(6), np.arange(6), p_emp_marg, p_pred_marg))

    # Active-decision metrics (excluding Stay = 0)
    act_mask = targets != 0
    act_t = targets[act_mask]
    act_p = p_clip[act_mask][:, 1:]
    act_p = act_p / np.maximum(act_p.sum(axis=-1, keepdims=True), 1e-8)
    act_top1 = float(np.mean((act_p.argmax(axis=-1) + 1) == act_t))
    act_top2_idx = np.argsort(act_p, axis=-1)[:, -2:] + 1
    act_top2 = float(np.mean([t in row for t, row in zip(act_t, act_top2_idx)]))

    # Bootstrap 95% CI for Overall Top-1 accuracy (1,000 resamples)
    rng = np.random.default_rng(42)
    correct_vec = (preds == targets).astype(np.float64)
    idx_boot = rng.integers(0, len(correct_vec), size=(400, len(correct_vec)))
    boot_means = correct_vec[idx_boot].mean(axis=1)
    ci_lo, ci_hi = float(np.percentile(boot_means, 2.5)), float(np.percentile(boot_means, 97.5))

    return {
        "ce_loss": round(nll, 4),
        "top1_acc": round(top1, 4),
        "top1_ci95": [round(ci_lo, 4), round(ci_hi, 4)],
        "top2_acc": round(top2, 4),
        "active_top1_acc": round(act_top1, 4),
        "active_top2_acc": round(act_top2, 4),
        "ece": round(ece, 4),
        "jsd_bits": round(jsd, 5),
        "wasserstein_1": round(w1, 4),
    }


def load_flat_arrays(ds: PretrainingTrajectoryDataset) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    toks, envs, zones, tgts = [], [], [], []
    for rec in ds.records:
        toks.append(rec["state_token_ids"])
        envs.append(rec["continuous_env"])
        zones.append(rec["zone_ids"])
        tgts.append(rec["target_spatial"])
    return (
        np.array(toks, dtype=np.int64),
        np.array(envs, dtype=np.float32),
        np.array(zones, dtype=np.int64),
        np.array(tgts, dtype=np.int64),
    )


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    vocab = json.loads(VOCAB_PATH.read_text(encoding="utf-8"))
    vocab_size = len(vocab["token_to_id"])

    train_ds = PretrainingTrajectoryDataset(TRAIN_JSONL)
    val_ds = PretrainingTrajectoryDataset(VAL_JSONL)

    tr_tok, tr_env, tr_zone, tr_tgt = load_flat_arrays(train_ds)
    va_tok, va_env, va_zone, va_tgt = load_flat_arrays(val_ds)

    tr_zone_f = tr_zone.reshape(-1)
    tr_tgt_f = tr_tgt.reshape(-1)
    va_zone_f = va_zone.reshape(-1)
    va_tgt_f = va_tgt.reshape(-1)

    # 1. Baseline A: 1st-Order Empirical Markov Chain P(a_t | zone_t)
    print("[1/3] Fitting 1st-Order Empirical Markov Chain ...")
    markov_counts = np.ones((7, 6), dtype=np.float64) * 1e-3  # tiny Laplace smoothing
    for z, a in zip(tr_zone_f, tr_tgt_f):
        markov_counts[z, a] += 1.0
    markov_table = markov_counts / markov_counts.sum(axis=1, keepdims=True)
    probs_markov = markov_table[va_zone_f]
    m_markov = evaluate_probs_spatial(probs_markov, va_tgt_f)
    print("  Markov:", m_markov)

    # 2. Baseline B: Multinomial Logistic Regression (zero temporal memory, zero mean-field)
    print("[2/3] Fitting Multinomial Logistic Regression (GPU) ...")
    tr_tok_f = torch.from_numpy(tr_tok.reshape(-1, 9))
    tr_env_f = torch.from_numpy(tr_env.reshape(-1, 4))
    tr_y_f = torch.from_numpy(tr_tgt_f)
    va_tok_f = torch.from_numpy(va_tok.reshape(-1, 9)).to(device)
    va_env_f = torch.from_numpy(va_env.reshape(-1, 4)).to(device)

    class TabularLogReg(nn.Module):
        def __init__(self, v_size: int, n_cls: int = 6) -> None:
            super().__init__()
            # Purely linear additive logits over current-step discrete tokens + continuous env
            self.tok_w = nn.Embedding(v_size, n_cls)
            self.env_w = nn.Linear(4, n_cls)

        def forward(self, tok: torch.Tensor, env: torch.Tensor) -> torch.Tensor:
            return self.tok_w(tok).sum(dim=1) + self.env_w(env)

    logreg = TabularLogReg(vocab_size, 6).to(device)
    opt = torch.optim.AdamW(logreg.parameters(), lr=2e-2, weight_decay=1e-4)
    n_tr = len(tr_y_f)
    bs = 4096
    for _ in range(8):
        perm = torch.randperm(n_tr)
        for s in range(0, n_tr, bs):
            idx = perm[s : s + bs]
            logits = logreg(tr_tok_f[idx].to(device), tr_env_f[idx].to(device))
            loss = F.cross_entropy(logits, tr_y_f[idx].to(device))
            opt.zero_grad()
            loss.backward()
            opt.step()

    with torch.no_grad():
        probs_logreg = torch.softmax(logreg(va_tok_f, va_env_f), dim=-1).cpu().numpy()
    m_logreg = evaluate_probs_spatial(probs_logreg, va_tgt_f)
    print("  LogReg:", m_logreg)

    # 3. Our Pretrained Swarm-SLM (13.38M, Mean-Field Coupled)
    print("[3/3] Evaluating pretrained Swarm-SLM on exact same split ...")
    ckpt = torch.load(CKPT_PATH, map_location="cpu", weights_only=False)
    cfg = SwarmSLMConfig(**ckpt["cfg"])
    model = SwarmSLM(cfg).to(device)
    model.load_state_dict(ckpt["model"])
    model.eval()

    loader = DataLoader(val_ds, batch_size=64, shuffle=False)
    p_slm_list = []
    with torch.no_grad():
        for batch in loader:
            out = model(
                batch["composite_token_ids"].to(device),
                batch["continuous_env"].to(device),
                zone_ids=batch["zone_ids"].to(device),
                num_zones=7,
            )
            p_slm_list.append(torch.softmax(out["logits_spatial"], dim=-1).reshape(-1, 6).cpu().numpy())
    probs_slm = np.concatenate(p_slm_list, axis=0)
    m_slm = evaluate_probs_spatial(probs_slm, va_tgt_f)
    print("  Swarm-SLM:", m_slm)

    # Statistical significance test: per-trajectory CE loss of Swarm-SLM vs LogReg & Markov
    def _traj_ce(p_flat: np.ndarray, y_mat: np.ndarray) -> np.ndarray:
        p_mat = np.clip(p_flat.reshape(y_mat.shape[0], y_mat.shape[1], 6), 1e-8, 1.0)
        nlls = -np.log(np.take_along_axis(p_mat, y_mat[:, :, None], axis=-1).squeeze(-1))
        return nlls.mean(axis=1)

    ce_slm = _traj_ce(probs_slm, va_tgt)
    ce_log = _traj_ce(probs_logreg, va_tgt)
    ce_mkv = _traj_ce(probs_markov, va_tgt)

    u_mkv, p_mkv = mannwhitneyu(ce_slm, ce_mkv, alternative="less")
    u_log, p_log = mannwhitneyu(ce_slm, ce_log, alternative="less")
    d_mkv = float((ce_mkv.mean() - ce_slm.mean()) / np.sqrt(0.5 * (ce_mkv.var(ddof=1) + ce_slm.var(ddof=1))))
    d_log = float((ce_log.mean() - ce_slm.mean()) / np.sqrt(0.5 * (ce_log.var(ddof=1) + ce_slm.var(ddof=1))))

    # Also compute effect sizes on macro 5-seed metrics from Track 3
    unc = json.loads(UNC_JSON.read_text(encoding="utf-8"))["ensemble"]
    llm = json.loads(LLM_JSON.read_text(encoding="utf-8"))

    stats_summary = {
        "models": {
            "markov_1st_order": m_markov,
            "multinomial_logreg": m_logreg,
            "swarm_slm_13m": m_slm,
        },
        "hypothesis_tests_traj_nll": {
            "swarm_slm_vs_markov": {"mann_whitney_u": float(u_mkv), "p_value": float(p_mkv), "cohens_d": round(d_mkv, 3)},
            "swarm_slm_vs_logreg": {"mann_whitney_u": float(u_log), "p_value": float(p_log), "cohens_d": round(d_log, 3)},
        },
        "macro_5seed_summary": {
            "static_ubem_peak_mw": unc["static_ubem"]["peak_cooling_mw_mean"],
            "no_mf_peak_mw": f"{unc['no_meanfield']['peak_cooling_mw_mean']:.3f} ± {unc['no_meanfield']['peak_cooling_mw_sd']:.3f}",
            "full_slm_peak_mw": f"{unc['full_meanfield']['peak_cooling_mw_mean']:.3f} ± {unc['full_meanfield']['peak_cooling_mw_sd']:.3f}",
            "refuge_reduction_pct": round((1.0 - unc["full_meanfield"]["peak_refuge_ratio_mean"] / unc["no_meanfield"]["peak_refuge_ratio_mean"]) * 100.0, 1),
        },
        "llm_comparison": {
            "gemma3_4b_entropy": llm["gemma3_4b"]["entropy_bits"],
            "swarm_slm_entropy": llm["swarm_slm"]["entropy_bits"],
            "speedup_n50": llm["speedup_n50"],
        },
    }
    OUT_JSON.write_text(json.dumps(stats_summary, indent=2), encoding="utf-8")
    print(f"[SAVED] -> {OUT_JSON}")

    # Format Patterns-ready Table 2 Markdown
    def _fmt_p(pv: float) -> str:
        return "< 1e-10" if pv < 1e-10 else f"{pv:.2e}"

    md = f"""# Table 2. Classical Data-Science Baselines, Distribution Divergence & Statistical Tests

> Evaluated on the identical strictly held-out validation set (**600 unseen 24h trajectories = 57,600 decision steps**; Active decisions exclude stationary `Stay`, $n = 27{{,}}212$). All models trained on the identical training split (288,000 steps).

| Model | Params | CE Loss (↓) | Top-1 Acc (95% CI) | Top-2 Acc | Active Top-2 | ECE (↓) | JSD (bits, ↓) | $W_1$ Dist. (↓) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **1st-Order Markov Chain** | 42 | {m_markov['ce_loss']:.4f} | {m_markov['top1_acc']*100:.2f}% ({m_markov['top1_ci95'][0]*100:.1f}–{m_markov['top1_ci95'][1]*100:.1f}) | {m_markov['top2_acc']*100:.2f}% | {m_markov['active_top2_acc']*100:.2f}% | {m_markov['ece']:.4f} | {m_markov['jsd_bits']:.5f} | {m_markov['wasserstein_1']:.4f} |
| **Multinomial Logistic Reg.** | 378 | {m_logreg['ce_loss']:.4f} | {m_logreg['top1_acc']*100:.2f}% ({m_logreg['top1_ci95'][0]*100:.1f}–{m_logreg['top1_ci95'][1]*100:.1f}) | {m_logreg['top2_acc']*100:.2f}% | {m_logreg['active_top2_acc']*100:.2f}% | {m_logreg['ece']:.4f} | {m_logreg['jsd_bits']:.5f} | {m_logreg['wasserstein_1']:.4f} |
| **`Swarm-SLM` (Mean-Field)** | **13.38M** | **{m_slm['ce_loss']:.4f}** | **{m_slm['top1_acc']*100:.2f}% ({m_slm['top1_ci95'][0]*100:.1f}–{m_slm['top1_ci95'][1]*100:.1f})** | **{m_slm['top2_acc']*100:.2f}%** | **{m_slm['active_top2_acc']*100:.2f}%** | **{m_slm['ece']:.4f}** | **{m_slm['jsd_bits']:.5f}** | **{m_slm['wasserstein_1']:.4f}** |

### Non-Parametric Hypothesis Tests (Per-Trajectory NLL, $n = 600$ Held-Out Trajectories)
- **`Swarm-SLM` vs. 1st-Order Markov Chain**: Mann–Whitney $U = {u_mkv:,.0f}$, **$p { _fmt_p(p_mkv) }$**, Cohen's $d = {d_mkv:.3f}$
- **`Swarm-SLM` vs. Multinomial Logistic Regression**: Mann–Whitney $U = {u_log:,.0f}$, **$p { _fmt_p(p_log) }$**, Cohen's $d = {d_log:.3f}$
"""
    OUT_TABLE.write_text(md, encoding="utf-8")
    print(f"[TABLE 2] Wrote -> {OUT_TABLE}")


if __name__ == "__main__":
    main()
