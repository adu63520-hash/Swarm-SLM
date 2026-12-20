# Swarm-SLM Model Card & Diagnostic Validation Report

## 1. Architecture Specification (`SwarmSLM`, ~13.38M Parameters)
- **Backbone**: 6-layer Pre-Norm Transformer (`d_model=384`, `n_heads=6`, `d_ff=1536`, `max_seq_len=96` steps = 24h at 15-min intervals).
- **Input Fusion**: Discrete 5D English Behavioral-Spatial-Thermal token embeddings (`vocab_size=58`) summed with sinusoidal/learned positional embeddings and a **differentiable continuous thermodynamic projection** (`[UTCI, T_op, crowding_ratio, time_of_day]`).
- **Multi-Agent Core**: Vectorized **$O(N)$ Spatial Mean-Field Graph Pooling** interleaved in every Transformer block (gated residual fusion across co-located agents sharing node $v \in \mathcal{V}$).
- **Factorized Output Heads**:
  1. `head_spatial` (6 classes: Stay, Surface, Shaded Arcade, Underground AC Link, TOD Mall Refuge, Scheduled Dest.);
  2. `head_metabolic` (4 classes: Seated Rest, Office Work, Retail Browse, Brisk Walk $\rightarrow$ sensible/latent W);
  3. `head_energy` (7 classes: None, Portal Crossing, Workstation Plug, Setpoint $-1^\circ\mathrm{C}$ / $-2^\circ\mathrm{C}$, Eco Setback, AC Off).

| Component | Parameter Count | Share |
| :--- | :---: | :---: |
| Embeddings & Continuous Env. Projection | 61,056 | 0.5% |
| Causal Temporal Multi-Head Attention (×6) | 3,552,768 | 26.6% |
| **$O(N)$ Spatial Mean-Field Layers (×6)** | **2,661,120** | **19.9%** |
| Feed-Forward Networks (×6) | 7,094,016 | 53.0% |
| Factorized Action Heads & LayerNorm | 7,313 | 0.1% |
| **Total Trainable Parameters** | **13,376,273** | **100.0%** |

## 2. How It Was Trained (Two-Stage Pretraining)
- **Dataset**: 3,000 train / 600 held-out val full-day (96-step) English trajectories (**345,600 decision steps**), anchored to **ASHRAE DB-II**, **NUS BUDS Wi-Fi & Cooling**, **BDG2 Weather/Archetypes**, **NYC TOD Ridership**, and **`gemma3:4b`** teacher situational priors.
- **Stage 1 (Epochs 1–6)**: Hard cross-entropy + `gemma3:4b` teacher soft-KL distillation ($\alpha=0.4$) + differentiable thermodynamic monotonicity penalty ($\beta=0.1$).
- **Stage 2 (Epochs 7–10)**: Activates $O(N)$ Spatial Mean-Field pooling + Rosenthal congestion potential penalty ($\lambda=0.5$), achieving best held-out validation CE loss **`2.0307`** at Epoch 10.

## 3. Held-Out Validation Metrics (600 Unseen Trajectories = 57,600 Steps)

| Action Head | Classes | CE Loss | Top-1 Acc | Top-2 Acc | Majority Baseline | Macro-F1 | ECE (Calibration) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Spatial Transition** | 6 | 1.2394 | **56.3%** | **69.7%** | 52.8% | 0.273 | **0.0157** |
| **Metabolic Activity** | 4 | 0.6352 | **68.4%** | **94.9%** | 45.4% | 0.702 | **0.0070** |
| **Building Energy Trigger** | 7 | 0.5922 | **73.7%** | **97.9%** | 68.8% | 0.310 | **0.0097** |

## 4. Physical & Multi-Agent Readiness Audits
- **Thermodynamic Monotonicity (UTCI $16^\circ\mathrm{C} \to 44^\circ\mathrm{C}$)**: AC-refuge probability rises by **+35.2 pp** with **100.0%** monotonic compliance.
- **Temporal Memory Advantage**: Composite CE loss drops from **`2.2921`** (memoryless Markov, $L=1$) to **`2.1638`** ($L=96$, full 24h causal history).
- **Mean-Field Coupling Responsiveness**: Activating $O(N)$ spatial mean-field pooling induces a measurable probabilistic shift (`L1 = 0.1247`, entropy `1.767 → 1.780 bits`), confirming live sensitivity to co-located neighbors.
