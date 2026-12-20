"""Colab-ready Two-Stage Pretraining Script for Swarm-SLM (PyTorch).

Supports:
- Stage 1: Empirically calibrated trajectory cross-entropy + Teacher soft-distribution
  KL distillation + differentiable thermodynamic monotonicity regularization;
- Stage 2: Multi-agent Spatial Mean-Field rollout training with Rosenthal congestion
  potential penalty and peer-group graph proximity regularization;
- Automatic checkpoint saving & resuming (designed for Google Colab + Google Drive).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from src.models.swarm_slm import SwarmSLM, SwarmSLMConfig

try:
    import torch
    import torch.nn.functional as F
    from torch.utils.data import DataLoader, Dataset
except ImportError:
    torch = None  # type: ignore[assignment]


if torch is not None:

    class PretrainingTrajectoryDataset(Dataset):
        """Loads tokenized 96-step English behavioral-thermal trajectories (.jsonl)."""

        def __init__(self, jsonl_path: Path) -> None:
            self.records = []
            with jsonl_path.open("r", encoding="utf-8") as f:
                for line in f:
                    if line.strip():
                        self.records.append(json.loads(line))

        def __len__(self) -> int:
            return len(self.records)

        def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
            rec = self.records[idx]
            return {
                "composite_token_ids": torch.tensor(rec["state_token_ids"], dtype=torch.long),
                "continuous_env": torch.tensor(rec["continuous_env"], dtype=torch.float32),
                "zone_ids": torch.tensor(rec["zone_ids"], dtype=torch.long),
                "target_spatial": torch.tensor(rec["target_spatial"], dtype=torch.long),
                "target_metabolic": torch.tensor(rec["target_metabolic"], dtype=torch.long),
                "target_energy": torch.tensor(rec["target_energy"], dtype=torch.long),
                "teacher_spatial_probs": torch.tensor(
                    rec["teacher_spatial_probs"], dtype=torch.float32
                ),
            }


def compute_thermodynamic_monotonicity_loss(
    model: SwarmSLM,
    composite_token_ids: "torch.Tensor",
    continuous_env: "torch.Tensor",
    cool_refuge_action_indices: tuple[int, ...] = (3, 4),
    cool_setpoint_action_indices: tuple[int, ...] = (3, 4),
) -> "torch.Tensor":
    """Penalize negative sensitivity of cooling/refuge logits w.r.t. UTCI and T_op."""
    env_req = continuous_env.detach().clone().requires_grad_(True)
    out = model(composite_token_ids=composite_token_ids, continuous_env=env_req)

    refuge_logit = out["logits_spatial"][..., list(cool_refuge_action_indices)].sum()
    setpoint_logit = out["logits_energy"][..., list(cool_setpoint_action_indices)].sum()

    grad_env = torch.autograd.grad(
        refuge_logit + setpoint_logit, env_req, create_graph=True
    )[0]
    # continuous_env[..., 0] = normalized UTCI, continuous_env[..., 1] = normalized T_op
    d_utci = grad_env[..., 0]
    d_top = grad_env[..., 1]
    return F.relu(-d_utci).mean() + F.relu(-d_top).mean()


def run_pretraining(
    corpus_dir: Path,
    checkpoint_dir: Path,
    epochs_stage1: int = 5,
    epochs_stage2: int = 3,
    batch_size: int = 64,
    lr: float = 3e-4,
) -> None:
    if torch is None:
        raise RuntimeError(
            "PyTorch is required to run pretraining. Install on Colab or run `uv sync --extra train`."
        )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    vocab = json.loads((corpus_dir / "vocab_en.json").read_text(encoding="utf-8"))

    cfg = SwarmSLMConfig(vocab_size=len(vocab["token_to_id"]))
    model = SwarmSLM(cfg).to(device)
    print(f"[Swarm-SLM] Initialized {model.count_parameters():,} parameters on {device}")

    train_ds = PretrainingTrajectoryDataset(corpus_dir / "swarm_slm_pretrain_train.jsonl")
    loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, drop_last=False)

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    ckpt_file = checkpoint_dir / "swarm_slm_latest.pt"

    start_epoch = 0
    if ckpt_file.exists():
        ckpt = torch.load(ckpt_file, map_location=device)
        model.load_state_dict(ckpt["model"])
        optimizer.load_state_dict(ckpt["optimizer"])
        start_epoch = int(ckpt["epoch"]) + 1
        print(f"[RESUME] Restored checkpoint from epoch {ckpt['epoch']}")

    total_epochs = epochs_stage1 + epochs_stage2
    num_zones = int(vocab.get("num_tod_zones", 7))

    for epoch in range(start_epoch, total_epochs):
        is_stage2 = epoch >= epochs_stage1
        stage_name = "Stage-2 (Swarm Mean-Field)" if is_stage2 else "Stage-1 (Distillation)"
        model.train()
        running_loss = 0.0

        for batch in loader:
            tok = batch["composite_token_ids"].to(device)
            env = batch["continuous_env"].to(device)
            zones = batch["zone_ids"].to(device) if is_stage2 else None

            out = model(
                composite_token_ids=tok,
                continuous_env=env,
                zone_ids=zones,
                num_zones=num_zones if is_stage2 else None,
            )

            ce_spatial = F.cross_entropy(
                out["logits_spatial"].reshape(-1, cfg.num_spatial_actions),
                batch["target_spatial"].to(device).reshape(-1),
            )
            ce_met = F.cross_entropy(
                out["logits_metabolic"].reshape(-1, cfg.num_metabolic_actions),
                batch["target_metabolic"].to(device).reshape(-1),
            )
            ce_eng = F.cross_entropy(
                out["logits_energy"].reshape(-1, cfg.num_energy_actions),
                batch["target_energy"].to(device).reshape(-1),
            )

            # Soft KL distillation against empirically calibrated teacher probabilities
            log_p_spatial = F.log_softmax(out["logits_spatial"], dim=-1)
            kl_distill = F.kl_div(
                log_p_spatial,
                batch["teacher_spatial_probs"].to(device),
                reduction="batchmean",
            )

            mono_loss = compute_thermodynamic_monotonicity_loss(model, tok, env)
            loss = ce_spatial + 0.5 * ce_met + 0.8 * ce_eng + 0.4 * kl_distill + 0.1 * mono_loss

            if is_stage2 and zones is not None:
                # Differentiable congestion potential over predicted AC refuge inflow probabilities
                p_spatial = log_p_spatial.exp()
                refuge_inflow_density = p_spatial[..., [3, 4]].sum(dim=-1).mean(dim=0)  # [T]
                congestion_loss = F.relu(refuge_inflow_density - 0.62).pow(2).mean()
                loss = loss + 0.5 * congestion_loss

            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            running_loss += float(loss.item())

        avg_loss = running_loss / max(len(loader), 1)
        print(f"[{stage_name}] Epoch {epoch + 1}/{total_epochs} | Loss = {avg_loss:.4f}")
        torch.save(
            {"epoch": epoch, "model": model.state_dict(), "optimizer": optimizer.state_dict()},
            ckpt_file,
        )


def main() -> None:
    parser = argparse.ArgumentParser(description="Pretrain Swarm-SLM (Stage 1 + Stage 2).")
    parser.add_argument("--corpus-dir", type=Path, default=Path("data/corpus"))
    parser.add_argument("--checkpoint-dir", type=Path, default=Path("checkpoints"))
    parser.add_argument("--epochs-stage1", type=int, default=5)
    parser.add_argument("--epochs-stage2", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=64)
    args = parser.parse_args()
    run_pretraining(
        corpus_dir=args.corpus_dir,
        checkpoint_dir=args.checkpoint_dir,
        epochs_stage1=args.epochs_stage1,
        epochs_stage2=args.epochs_stage2,
        batch_size=args.batch_size,
    )


if __name__ == "__main__":
    main()
