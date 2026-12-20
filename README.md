# Swarm-SLM: Coupled Crowd, Microclimate, and Building Energy Simulation in High-Density TOD Districts

> **Target Venues**: *Nature Cities* · *Applied Energy* · *Building and Environment* · *Sustainable Cities and Society*  
> **Language & Typography Standard**: 100% English data/tokens/codebase; strict **Times New Roman** (`STIX` math) vector typography across all figures.

---

## 1. Core Research Thesis

Urban Building Energy Modeling (UBEM) in high-density 3D Transit-Oriented Development (TOD) districts breaks down during extreme microclimatic events (e.g., urban heatwaves) because conventional simulators rely on **static ASHRAE occupancy schedules** or **memoryless Markov chains**, missing **microclimate-driven 3D thermal refuge migration** (pedestrians shifting from sun-exposed street canyons into air-conditioned underground walkways, commercial atriums, and transit concourses) and its nonlinear feedback on **fresh-air ventilation loads, entrance infiltration cooling loads, thermostat interventions, and anthropogenic heat rejection ($Q_{\text{AH}}$)**.

Conversely, general-purpose Large Language Models (1B–70B LLMs) fail at city-block swarm scales ($N = 10{,}000\text{--}50{,}000$ agents) due to:
1. **Swarm Mode Collapse** (solitary autoregressive pretraining causes homogeneous crowd herding without congestion equilibrium);
2. **Memory & Throughput Explosion** (verbose natural-language KV caches exceed hundreds of gigabytes at $N=50{,}000$);
3. **Topological & Thermodynamic Blindness** (lack of spatial adjacency invariance and thermal monotonicity).

**Swarm-SLM** resolves this trade-off by pretraining a domain-specialized **10M–20M Temporal-Spatial Mean-Field Small Language Model** over a compact **5D English Spatial-Thermal-Behavioral Grammar**:
- **Micro Scale (Colab GPU Pretraining)**: Distills real human empirical priors (ASHRAE Global Thermal Comfort Database II, Building Data Genome Project 2, and urban mobility/time-use distributions) with optional local Teacher-LLM (`Ollama`) semantic stitching and empirical distribution calibration.
- **Meso Scale (Mathematical Coupling)**: Enforces 3D architectural graph masks, potential-game congestion equilibrium ($O(N)$ spatial mean-field interaction layer), and peer-group coordination.
- **Macro Scale (Local 64 GB Unified-Memory Benchmark)**: Drives 10,000–50,000 concurrent occupants coupled bi-directionally with an RC building thermal network and street-canyon anthropogenic heat balance.

---

## 2. Repository Structure

```text
llmhumanagemt/
├── configs/
│   └── swarm_slm_schema.yaml          # Canonical English 5D token vocabulary & physical parameter mappings
├── docs/
│   └── METHODOLOGY_AND_FORMULATION.md # Mathematical derivations for Micro-Meso-Macro coupling & pretraining losses
├── data/
│   ├── raw/                           # Downloaded peer-reviewed open empirical datasets
│   ├── processed/                     # Extracted empirical priors & calibrated transition tables
│   └── corpus/                        # English tokenized pretraining sequences (.jsonl / .parquet)
├── figures/                           # Publication-ready figures (Times New Roman, 300+ DPI PNG & editable PDF)
└── src/
    ├── viz/
    │   └── pub_style.py               # Journal typography & plotting enforcement (Times New Roman + STIX)
    ├── data/
    │   ├── fetch_open_datasets.py     # Step 1a: Ingest open empirical datasets (ASHRAE DB-II, BDG2, Mobility)
    │   ├── extract_empirical_priors.py# Step 1b: Fit thermal-comfort, adaptive setpoint & diurnal activity priors
    │   └── build_pretraining_corpus.py# Step 1c: Generate empirically calibrated English pretraining token corpus
    └── models/
        └── swarm_slm.py               # Temporal-Spatial Mean-Field Transformer (~12M parameters, PyTorch)
```

---

## 3. Quick Start (Phase 1: Open Data $\rightarrow$ Pretraining Corpus)

```bash
# 1. Create and sync virtual environment via uv
uv sync

# 2. Download peer-reviewed open empirical datasets (ASHRAE DB-II, BDG2 metadata/weather)
uv run python -m src.data.fetch_open_datasets

# 3. Fit empirical thermal-comfort, setpoint-adaptation, and diurnal activity priors
uv run python -m src.data.extract_empirical_priors

# 4. Build empirically calibrated English pretraining corpus & diagnostic figures
uv run python -m src.data.build_pretraining_corpus
```
