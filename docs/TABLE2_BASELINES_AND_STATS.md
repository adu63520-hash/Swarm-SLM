# Table 2. Comprehensive Baselines: Statistical, Nonlinear, Recurrent & Swarm-SLM

> Evaluated on the identical strictly held-out validation split (**600 unseen 24h trajectories = 57,600 decision steps**; Active Top-2 excludes stationary `Stay`, $n = 27{,}212$).

| Model | Params | CE Loss (↓) | Top-1 (95% CI) | Active Top-2 (↑) | ECE (↓) | JSD (bits) | $W_1$ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 1st-Order Markov | 42 | 1.3502 | 52.8% (52.3–53.2) | 48.28% | 0.0047 | 0.00002 | 0.0148 |
| Multinomial LogReg | 378 | 1.3017 | 54.1% (53.7–54.5) | 54.05% | 0.0183 | 0.00007 | 0.0072 |
| Tabular MLP (no mem.) | 23,878 | 1.2729 | 55.0% (54.7–55.5) | 54.79% | 0.0088 | 0.00015 | 0.0378 |
| 2-Layer GRU (no MF) | 178,374 | 1.2493 | 55.9% (55.5–56.3) | 55.50% | 0.0077 | 0.00019 | 0.0219 |
| **`Swarm-SLM` (MF)** | **13.38M** | **1.2398** | **56.3% (55.9–56.7)** | **56.30%** | **0.0157** | **0.00023** | **0.0350** |
