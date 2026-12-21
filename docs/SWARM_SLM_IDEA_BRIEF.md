# Swarm-SLM: Research Idea & Technical Brief

> **Target Journal**: *Nature Cities* (fallback: *One Earth* → *Nature Communications*)  
> **Working Title**: *Heat-driven pedestrian redistribution amplifies cooling demand in urban transit districts*  
> **Repository**: https://github.com/adu63520-hash/Swarm-SLM  
> **Authors**: Deli Liu, Xiaoping Zhou* (`zhouxiaoping@bucea.edu.cn`), Yu Li — Beijing University of Civil Engineering and Architecture

---

## 1. Core Research Question (Scientific Positioning)

During extreme heatwaves, pedestrians in dense 3D transit-oriented development (TOD) districts leave sun-exposed street canyons and shift into shaded arcades, underground links, and air-conditioned mall atriums. This mass redistribution triggers three coupled physical effects:
1. Higher indoor occupant sensible/latent heat gain and demand-controlled fresh-air loads;
2. Surge in portal/door-opening hot-air infiltration loads;
3. Increased chiller waste heat ($Q_{\mathrm{AH}}$) rejected back into outdoor street canyons.

**Key scientific question**: *How much does human heat-adaptation mobility amplify district cooling demand, and how can urban spatial design (shading, underground connectivity, distributed refuges) break or mitigate this feedback loop?*

---

## 2. Why Pretrain a Specialized Small Language Model (Instead of 1B–70B LLMs)?

General-purpose LLMs fail in city/district-scale multi-agent simulation for three fundamental reasons:
1. **Compute & memory wall**: Verbose natural-language prompts and KV caches cannot scale to 10,000–50,000 concurrent agents on one workstation.
2. **Swarm mode collapse (herding)**: Pretrained on single-speaker text without crowd-congestion priors, LLMs send nearly all agents into the exact same shelter under the same heatwave prompt.
3. **Physical & topological blindness**: No built-in 3D architectural reachability mask or thermodynamic monotonicity guarantee.

**Swarm-SLM** is a **13.38M-parameter (52 MB FP32)** Transformer pretrained from scratch over a **58-token structured physical–behavioral vocabulary** instead of natural language.

---

## 3. Data Strategy (Empirical Anchoring + Teacher Distillation)

Rather than inventing arbitrary rules or tracking identifiable personal GPS data (privacy-by-design), the pretraining corpus (3,600 full-day 96-step trajectories = **345,600 decision steps**; 3,000 train / 600 held-out val) is anchored to four open datasets + one local text teacher:

1. **ASHRAE Global Thermal Comfort Database II** (`107,923` records; `85,211` preference votes): fits logistic cooling-preference midpoint ($T_{\mathrm{op}} = 26.99^\circ\mathrm{C}$) and warm-discomfort curves.
2. **NUS BUDS Lab District Wi-Fi Occupancy & Cooling** (`37` buildings): diurnal indoor occupancy rhythm and occupancy-to-chilled-water coupling (mean $r = 0.40$, slope $= 0.28$).
3. **Building Data Genome Project 2 (BDG2)**: empirical temperate ($T_{\max} = 25.1^\circ\mathrm{C}$) vs. heatwave ($T_{\max} = 37.4^\circ\mathrm{C}$) weather curves.
4. **NYC Open Data — MTA Subway Hourly Ridership** (`50,000` records, July 2024): real morning/evening TOD transit pulses and Manhattan station coordinates.
5. **Local Teacher Model (`gemma3:4b` via Ollama, strict JSON schema, $T=0.0$)**: supplies situational extreme-heat routing soft-priors ($\mathrm{UTCI}=40^\circ\mathrm{C}$).
6. **External plausibility check**: **4,074** disclosed Midtown Manhattan buildings from **NYC Local Law 84** (`IQR 166.2–263.1 kWh/m²/yr`).

---

## 4. Model Design: 5D Grammar, Architecture & Two-Stage Pretraining

### 4.1 Compact 5D State–Action Grammar (`vocab_size = 58`)
- **State tuple** $s_t^{(i)} = (c_i, v_t^{(i)}, e_t, m_t, h_{<t}^{(i)})$: persona, thermal sensitivity, social group, 3D TOD zone (7 types), UTCI bin, indoor $T_{\mathrm{op}}$ bin, thermal shock, crowding ratio, neighbor inflow trend.
- **Continuous physics vector** $[\mathrm{UTCI}, T_{\mathrm{op}}, \rho_t, t/24]$ via differentiable linear projection (allows exact $\partial z / \partial \mathrm{UTCI}$ gradients).
- **Three factorized output heads**:
  - `Spatial` (6 actions, masked by 3D graph adjacency $\mathcal{E}$);
  - `Metabolic` (4 classes → sensible/latent W);
  - `Energy` (7 triggers: none, portal crossing, workstation plug, $\pm \Delta T_{\mathrm{set}}$, AC off).

### 4.2 Architecture (`13,376,273` params)
- 6-layer Pre-Norm Transformer (`d_model=384`, `n_heads=6`, `d_ff=1536`, `max_seq_len=96` = 24h at 15-min steps).
- **Core innovation — $O(N)$ Spatial Mean-Field Graph Pooling** (2.66M params, 19.9%): every block aggregates hidden states of co-located agents sharing zone $v$ via vectorized scatter-mean and gated residual fusion — eliminating $O(N^2)$ natural-language chat.

### 4.3 Two-Stage Pretraining Objectives (Google Colab GPU, 10 epochs)
- **Stage 1 (Epochs 1–6)**: Hard cross-entropy + `gemma3:4b` soft-KL distillation ($\alpha = 0.4$) + differentiable thermodynamic monotonicity penalty ($\beta = 0.1$).
- **Stage 2 (Epochs 7–10)**: Activates $O(N)$ spatial mean-field pooling + Rosenthal congestion potential loss ($\lambda = 0.5$): $\sum_{t,v} \max(0, \rho_t(v) - \rho_{\mathrm{crit}}(v))^2$.
- **Convergence**: Best held-out validation CE = **`2.0307`** (Epoch 10); Stage 2 adds only **`+9.8%` runtime/epoch** (`13.63 s → 14.97 s`).

---

## 5. Key Verified Quantitative Results

### 5.1 Scalability & Head-to-Head vs. `gemma3:4b` (AMD Radeon 8060S, 64 GB Unified Memory)
- **Single-workstation scaling ($N = 100 \to 50{,}000$)**: strictly linear $O(N)$, **`16,955 agents/s`**, **`2.95 s / 15-min step`** at **50,000 agents**, peak GPU memory flat at **`442.7 MB`**.
- **vs. `gemma3:4b` ($N = 50$, 13:00 heatwave, $\mathrm{UTCI}=40.5^\circ\mathrm{C}$)**:
  - Latency: **`4.83 ms`** vs. `12,111.1 ms` (**`2,507×` faster**).
  - Top-1 herding (mode collapse): **`44.0%`** vs. `68.0%` (`−24.0 pp`).
  - Action entropy $H$: **`1.925 bits`** vs. `0.904 bits`.

### 5.2 Model Validation & Progressive Baselines (`57,600` held-out steps; `27,212` active steps)
- **Calibration (ECE)**: Spatial **`0.0152`**, Metabolic **`0.0057`**, Energy **`0.0097`**.
- **Thermodynamic monotonicity**: **`100.0%`** compliant (both in-distribution `16–44°C` and OOD `38–52°C`).
- **Progressive baselines**: CE / Active Top-2 improves monotonically:  
  `Markov (1.3502, 48.3%)` → `LogReg (1.3017, 54.1%)` → `MLP (1.2729, 54.8%)` → `GRU-2L (1.2493, 55.5%)` → **`Swarm-SLM (1.2398, 56.3%)`** (`p < 1e-10` vs. Markov, `p = 3.62e-7` vs. LogReg).
- **Zero-shot 25→12 building hourly cooling holdout (NUS BUDS)**: dynamic occupancy reduces hourly RMSE from `0.2511 → 0.2433` (**`−3.1%`**, mean $r = 0.388$).

### 5.3 Macro Coupled Energy & Counterfactuals (`S0–S4`, $N = 10{,}000$)
| Scenario | Peak (MW) | Daily (MWh) | Refuge $\rho$ |
| :--- | :---: | :---: | :---: |
| S0 Static ASHRAE | 4.551 | 56.06 | 0.188 |
| S1 + Routine dynamic crowd | 4.767 | 63.83 | 0.282 |
| S2 + Heatwave adapt. (no MF) | 5.617 | 81.68 | 0.753 |
| S3 + Congestion equilibrium | 5.274 | 78.38 | 0.563 |
| **S4 + Canyon waste-heat feedback** | **5.323** | **78.90** | **0.563** |

- Net increase: **`+40.7%` vs. S0** (static sits `28.9%` lower) and **`+23.6%` vs. routine dynamic S1**.
- Sequential attribution of net `+22.84 MWh`: routine crowd `+34.0%`, heatwave refuge seeking **`+78.2%`**, congestion control **`−14.4%`**, canyon waste heat `+2.3%`.
- Portal infiltration peak jumps **`13.3×`** (`0.018 → 0.239 MW`).

### 5.4 Paired 3-Seed Closed-Loop Urban Typologies (`Type A–F`) & Interventions ($N = 4{,}000$)
- **Type D (High-conn. underground net.)**: highest daily cooling **`49.33 MWh`** (**`+5.3%`**, peak `+2.6%`, $E_{\mathrm{heat}}$ `−0.1%` vs. Type F).
- **Type E (Distributed small refuges)**: **win–win** — daily **`42.91 MWh` (`−8.4%`)**, peak **`3.27 MW` (`−4.4%`)**, **$E_{\mathrm{heat}}$ `32.93 deg·h` (`−3.1%`)**.
- **`+30%` street shading**: **win–win** — energy **`−6.3%`**, peak **`−5.0%`**, $E_{\mathrm{heat}}$ **`−4.4%`**.
- **`+1°C` AC setpoint**: energy `−8.3%`, peak `−4.7%`, $E_{\mathrm{heat}}$ `−0.6%`.
- **Portal vestibule buffers**: energy `−1.5%`, peak `−1.5%`, $E_{\mathrm{heat}}$ `0.0%`.

---

## 6. Known Limitations & High-Value Next Steps (For Other Models to Critique/Extend)

1. **Corpus provenance**: Anchored to empirical marginals + `gemma3:4b` soft priors rather than raw longitudinal individual GPS trajectories (partially mitigated by 25→12 unseen NUS BUDS holdout & Manhattan MTA timing check, mean $r = 0.55$).
2. **Manhattan underground topology**: Dashed links in Fig. 5a represent a *hypothetical simulated topology*, not verified continuously air-conditioned MTA tunnels.
3. **Model baseline gap**: A 178K-param GRU nearly matches single-agent CE loss (`1.2493` vs. `1.2398`); adding a **`GRU + Mean-Field + Monotonicity`** closed-loop ablation is a great next experiment.
4. **Thermal physics scope**: First-order RC network simulates summer cooling only (explains gap below annual NYC LL84 whole-building EUI IQR). Coupling with EnergyPlus / Urban Weather Generator / CFD and multi-city transfer are key future extensions.

---

## 7. Prompt Ideas When Sharing This Brief With Another Model
- *"Critique this Swarm-SLM manuscript from the perspective of a Nature Cities Reviewer #2 and flag any weak causal claims."*
- *"Design a GRU + Mean-Field + Monotonicity ablation experiment matching `src/models/swarm_slm.py`."*
- *"Propose stronger wording for the Introduction/Discussion to tighten the adaptation-vs-mitigation urban planning narrative."*
