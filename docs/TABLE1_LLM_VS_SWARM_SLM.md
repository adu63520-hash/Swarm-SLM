# Table 1. Live Head-to-Head Comparison: General-Purpose `gemma3:4b` vs. Pretrained `Swarm-SLM`

> Evaluated on the exact same workstation (**AMD Radeon 8060S GPU, 64 GB Unified Memory**) under an identical **Extreme Heatwave midday state** (13:00, outdoor $\mathrm{UTCI} = 40.5^\circ\mathrm{C}$, indoor AC $= 24.0^\circ\mathrm{C}$, $N = 50$ heterogeneous TOD agents).

| Metric | `gemma3:4b` (Ollama, Solitary Prompt) | **`Swarm-SLM` (13.38M, Mean-Field)** | Advantage |
| :--- | :---: | :---: | :---: |
| **Model Weights / Footprint** | ~3.4 GB (Q4) | **52 MB (FP32)** | **65× smaller** |
| **Action Space Entropy $H$ (bits, max 2.585)** | 0.904 | **1.925** | **+1.021 bits diversity** |
| **Top-1 Action Concentration (Mode Collapse)** | **68.0%** | **44.0%** | **−24.0 pp herding** |
| **Total Step Latency ($N = 50$)** | 12,111.1 ms | **4.83 ms** | **2,507× faster** |
| **Effective Throughput (agents/s)** | 4.13 | **10,347** | **2,505× higher** |
| **Step Time at $N = 10{,}000$ Agents** | ~2,422 s *(extrap.)* | **0.581 s** *(measured)* | **City-scale feasible** |
| **Step Time at $N = 50{,}000$ Agents** | ~12,111 s *(extrap.)* | **2.949 s** *(measured)* | **Real-time interactive** |
