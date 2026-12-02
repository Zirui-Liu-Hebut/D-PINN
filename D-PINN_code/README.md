# D-PINN: Local Residual-History Calibration for Adaptive Space–Time Collocation

Reference implementation and archived per-seed summary data for:

> **Local residual-history calibration for adaptive space–time collocation in physics-informed neural networks**  
> Zirui Liu and Bin Cao*  
> School of Science, Hebei University of Technology, Tianjin 300401, China  
> *Corresponding author: `caobin@scse.hebut.edu.cn`

## Repository Structure

```text
.
├── code/                      # Core D-PINN solver, stratified sampler, BRDR weighting, and entry scripts
│   ├── run_suite.py           # Main suite runner for Burgers and Allen–Cahn benchmarks
│   ├── run_marching.py        # Advection / marching benchmark runner
│   ├── policies.py            # Decoupled IDW weight transfer & current-residual history calibration
│   ├── brdr.py                # Balanced residual decay rate (BRDR) recursive weighting
│   ├── training_engine.py     # Shared PirateNets / SOAP training loop
│   └── vendor/                # Vendored SOAP, Schedule-Free, and reference utilities
├── data/                      # Reference solution files (Burgers & Allen–Cahn)
├── results/                   # Archived per-seed error tables reproducing reported paper statistics
│   ├── current_per_seed.csv
│   ├── allen_history_summary.csv
│   └── B-RESET-05/
│       ├── per_seed_errors.csv
│       └── operation_counts.csv
├── requirements.txt
└── LICENSE
```

## Environment Setup

```bash
pip install -r requirements.txt
```

## Quick Start

Inspect available suite configurations and CLI options:

```bash
python code/run_suite.py --help
```

Example run on the viscous Burgers benchmark:

```bash
python code/run_suite.py --problem burgers --seeds 401
```

## Archived Summary Data

- `results/current_per_seed.csv`: Per-seed space–time, final-time, and maximum absolute errors across core Burgers comparisons (`B-SYS`, `B-HIST`, `B-CHEN`).
- `results/allen_history_summary.csv`: Matched five-seed Allen–Cahn history-calibration ablation (`A-HIST`, 27.18% mean space–time error reduction).
- `results/B-RESET-05/`: Joint state-reset ablation per-seed errors and operation counts (seeds `97101`, `97102`, `97111–97113`).

## License

This project is released under the MIT License (see `LICENSE`).
