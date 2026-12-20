"""Track 2: Active-Decision Evaluation (fixing Stay imbalance bias) & OOD Audit.

Evaluates `checkpoints/swarm_slm_best.pt` strictly on:
1. Active relocation/refuge decisions (`target_spatial != 0`), separating genuine
   route-choice intelligence from trivial stationary indoor `Stay` dominance;
2. Out-of-distribution (OOD) extreme heatwave stress test (UTCI 42..50 C), verifying
   zero physical collapse or inverse thermal response beyond training bounds.
"""

from __future__ import annotations

import json
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import DataLoader

from src.models.pretrain_pipeline import PretrainingTrajectoryDataset
from src.models.swarm_slm import SwarmSLM, SwarmSLMConfig

PROJECT_ROOT = Path(__file__).resolve().parents[2]
CKPT_PATH = PROJECT_ROOT / "checkpoints" / "swarm_slm_best.pt"
VAL_JSONL = PROJECT_ROOT / "data" / "corpus" / "swarm_slm_pretrain_val.jsonl"
VOCAB_PATH = PROJECT_ROOT / "data" / "corpus" / "vocab_en.json"
OUT_JSON = PROJECT_ROOT / "data" / "processed" / "active_and_ood_validation.json"

ACTIVE_LABELS = ["Surface", "Arcade", "UG AC", "Mall", "Dest."]


def compute_macro_f1_subset(preds: np.ndarray, targets: np.ndarray, classes: list[int]) -> float:
    f1s = []
    for c in classes:
        tp = float(np.sum((preds == c) & (targets == c)))
        fp = float(np.sum((preds == c) & (targets != c)))
        fn = float(np.sum((preds != c) & (targets == c)))
        if tp + fp + fn == 0:
            continue
        f1s.append((2.0 * tp) / max(2.0 * tp + fp + fn, 1e-9))
    return float(np.mean(f1s)) if f1s else 0.0


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    vocab = json.loads(VOCAB_PATH.read_text(encoding="utf-8"))
    tok2id = vocab["token_to_id"]
    ckpt = torch.load(CKPT_PATH, map_location="cpu", weights_only=False)
    cfg = SwarmSLMConfig(**ckpt["cfg"])
    model = SwarmSLM(cfg).to(device)
    model.load_state_dict(ckpt["model"])
    model.eval()

    ds = PretrainingTrajectoryDataset(VAL_JSONL)
    loader = DataLoader(ds, batch_size=64, shuffle=False)

    probs_list, tgt_list = [], []
    with torch.no_grad():
        for batch in loader:
            out = model(
                batch["composite_token_ids"].to(device),
                batch["continuous_env"].to(device),
                zone_ids=batch["zone_ids"].to(device),
                num_zones=7,
            )
            probs_list.append(torch.softmax(out["logits_spatial"], dim=-1).reshape(-1, 6).cpu().numpy())
            tgt_list.append(batch["target_spatial"].reshape(-1).numpy())

    probs = np.concatenate(probs_list, axis=0)
    targets = np.concatenate(tgt_list, axis=0)

    # Filter strictly to ACTIVE movement decisions (exclude Stay = 0)
    act_mask = targets != 0
    act_targets = targets[act_mask]
    # Conditional distribution over the 5 active movement branches [1..5]
    act_probs = probs[act_mask][:, 1:]
    act_probs = act_probs / np.maximum(act_probs.sum(axis=-1, keepdims=True), 1e-8)
    act_preds = act_probs.argmax(axis=-1) + 1  # back to 1..5

    top1 = float(np.mean(act_preds == act_targets))
    top2_idx = np.argsort(act_probs, axis=-1)[:, -2:] + 1
    top2 = float(np.mean([t in row for t, row in zip(act_targets, top2_idx)]))
    maj_base = float(np.bincount(act_targets, minlength=6)[1:].max() / len(act_targets))
    macro_f1 = compute_macro_f1_subset(act_preds, act_targets, [1, 2, 3, 4, 5])

    cm_active = np.zeros((5, 5), dtype=np.float64)
    for t, p in zip(act_targets, act_preds):
        cm_active[int(t) - 1, int(p) - 1] += 1.0
    cm_active_norm = cm_active / np.maximum(cm_active.sum(axis=1, keepdims=True), 1.0)

    # OOD Extreme Heatwave Stress Test (UTCI 42..52 C, beyond normal training bulk)
    ood_utci = np.linspace(38.0, 52.0, 15)
    base_row = [
        "ROLE_RETAIL_SHOPPER",
        "SENS_NEUTRAL",
        "GROUP_SOLO",
        "SPACE_STREET_EXPOSED",
        "UTCI_EXTREME_HEAT",
        "TOP_HOT_UNCOND",
        "SHOCK_MILD",
        "CROWD_MODERATE",
        "FLOW_STEADY",
    ]
    tok_ood = torch.tensor([[[tok2id[x] for x in base_row]] * 4] * len(ood_utci), dtype=torch.long, device=device)
    env_ood = np.zeros((len(ood_utci), 4, 4), dtype=np.float32)
    env_ood[:, :, 0] = ((ood_utci - 25.0) / 15.0)[:, None]
    env_ood[:, :, 1] = ((ood_utci - 24.0) / 8.0)[:, None]
    env_ood[:, :, 2] = 0.50
    env_ood[:, :, 3] = 13.5 / 24.0
    with torch.no_grad():
        out_ood = model(tok_ood, torch.tensor(env_ood, device=device))
        p_ood = torch.softmax(out_ood["logits_spatial"][:, -1, :], dim=-1).cpu().numpy()

    p_refuge_ood = p_ood[:, 3] + p_ood[:, 4]
    p_surface_ood = p_ood[:, 1]
    ood_mono_ok = int(np.sum(np.diff(p_refuge_ood) >= -1e-4))
    ood_mono_pct = float(ood_mono_ok / max(len(ood_utci) - 1, 1) * 100.0)

    report = {
        "n_total_steps": int(len(targets)),
        "n_active_steps": int(act_mask.sum()),
        "active_fraction": round(float(act_mask.mean()), 4),
        "active_top1_acc": round(top1, 4),
        "active_top2_acc": round(top2, 4),
        "active_majority_baseline": round(maj_base, 4),
        "active_random_baseline": 0.20,
        "active_macro_f1": round(macro_f1, 4),
        "active_labels": ACTIVE_LABELS,
        "cm_active_row_norm": [[round(float(v), 4) for v in row] for row in cm_active_norm],
        "ood_utci_sweep_c": [round(float(v), 1) for v in ood_utci],
        "ood_p_ac_refuge": [round(float(v), 4) for v in p_refuge_ood],
        "ood_p_surface": [round(float(v), 4) for v in p_surface_ood],
        "ood_monotonicity_compliance_pct": round(ood_mono_pct, 2),
    }
    OUT_JSON.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(
        f"[TRACK 2] Active (n={act_mask.sum():,}): Top-1={top1*100:.1f}%, "
        f"Top-2={top2*100:.1f}%, Macro-F1={macro_f1:.3f} (Maj Base={maj_base*100:.1f}%) | "
        f"OOD Mono={ood_mono_pct:.1f}%"
    )


if __name__ == "__main__":
    main()
