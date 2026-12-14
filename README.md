## What This Project Does

This codebase implements and benchmarks Stability-Weighted Graph Laplacian Regularization for semi-supervised  classification.

Given training features $X \subset \mathbb{R}^p$ with a small labeled subset and abundant unlabeled points, the pipeline
1. Builds an $k$-NN graph on training features only with Gaussian affinities $W_{ij} = \exp(-\|x_i - x_j\|_2^2 / (2 h^2))$, where $h = d_{\text{med},k}$ is the median $k$-th nearest-neighbor distance.
2. Generates $T$ isotropic Gaussian perturbations of the training coordinates ($x_i^{(t)} = x_i + \epsilon_i^{(t)}$, $\epsilon_i^{(t)} \sim \mathcal{N}(0, \tau^2 I_p)$), rebuilds the $k$-NN graph for each perturbation, and computes each edge's survival frequency $s_{ij} \in [0, 1]$.
3. Reweights affinities ($\widetilde{W}_{ij} = W_{ij} s_{ij}$), rescales total edge mass ($\widehat{W}_{ij}$), and trains an MLP encoder ($p \to 64 \to 64 \to 16 \to C$, ReLU) with Adam under a combined cross-entropy + normalized graph Dirichlet energy loss.

The codebase compares five methods across Two Moons (2D) and 40-D PCA Fashion-MNIST under matched validation tuning and leakage-free train/validation/test splits:
- `supervised`: Supervised MLP baseline ($\lambda = 0$)
- `standard_laplacian`: Standard $k$-NN Laplacian
- `mutual_knn`: Mutual $k$-NN Laplacian
- `stability_weighted`: Stability-Weighted Laplacian
- `shuffled_stability`: Distance-binned shuffled-stability control (10 quantile edge-length bins)

### Code Layout

```text
├── pyproject.toml             # Package metadata and pytest config
├── requirements.txt           # Python dependencies
├── configs/                   # YAML experiment configs (Two Moons & Fashion-MNIST)
├── src/swglr/
│   ├── data.py                # Dataset loading, train-only PCA, stratified splits
│   ├── graphs.py              # k-NN graphs, stability estimation, shuffled control, diagnostics
│   ├── laplacian.py           # Sparse Laplacian and normalized Dirichlet energy loss
│   ├── models.py              # SemiSupervisedMLP and representation metrics
│   ├── train.py               # Training loop, early stopping, validation lambda tuning
│   └── experiments.py         # Experiment orchestration and paired statistical summaries
├── scripts/
│   ├── train.py               # Train and save a single model run
│   ├── evaluate.py            # Evaluate a saved checkpoint or summarize raw CSV results
│   ├── run_experiments.py     # Run full multi-seed benchmark stages
│   ├── generate_tables.py     # Generate CSV/LaTeX result tables from raw CSVs
│   ├── generate_figures.py    # Generate plots from raw experiment outputs
│   └── reproduce_paper.py     # End-to-end driver (tests + experiments + tables/figures)
└── tests/                     # Unit tests for graphs, Laplacian math, and leakage checks
```

---

## Installation

Requires **Python 3.10+** (CPU-only; no GPU required). From the code root directory (where `pyproject.toml` and `requirements.txt` reside):

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
pip install --no-deps -e .
```

### Dependencies (`requirements.txt`)
- `torch>=2.2.0`
- `numpy>=1.26.0`
- `scipy>=1.12.0`
- `scikit-learn>=1.4.0`
- `matplotlib>=3.8.0`
- `pyyaml>=6.0.1`
- `pytest>=8.0.0`

### Datasets
- **Two Moons:** Generated automatically on the fly with `scikit-learn`'s `make_moons` (no download needed).
- **Fashion-MNIST:** Downloaded automatically on first run via `sklearn.datasets.fetch_openml("Fashion-MNIST", version=1)` and cached locally at `data/fashion_mnist_raw.npz`.

---

## Exact Commands to Train and Evaluate

Run all commands from the code root directory with the virtual environment activated (or prefix `python` with `.venv/bin/python`).

### 1. Verify Installation (Unit Tests)

```bash
pytest -v
```

### 2. Train a Single Model

Train a single Two Moons run (validation-tuned $\lambda$ by default) and save the model checkpoint + JSON metrics:

```bash
python scripts/train.py \
  --dataset two_moons \
  --method stability_weighted \
  --noise 0.30 \
  --n-labeled 20 \
  --k 10 \
  --num-perturbations 20 \
  --tau-scale 0.75 \
  --seed 0 \
  --save-checkpoint
```

Train a single 40-D PCA Fashion-MNIST run:

```bash
python scripts/train.py \
  --dataset fashion_mnist \
  --method stability_weighted \
  --noise 0.0 \
  --n-labeled 200 \
  --k 15 \
  --num-perturbations 20 \
  --tau-scale 0.75 \
  --max-epochs 300 \
  --patience 50 \
  --seed 0 \
  --save-checkpoint
```

*Valid `--method` values:* `supervised`, `standard_laplacian`, `mutual_knn`, `stability_weighted`, `shuffled_stability`. Pass `--lam <value>` to train with a fixed regularization weight instead of tuning on the validation set.

### 3. Evaluate a Saved Checkpoint or Experiment Results

Evaluate a saved `.pt` checkpoint on the held-out validation and test splits:

```bash
python scripts/evaluate.py --checkpoint results/single_run/two_moons_stability_weighted_n0.3_L20_s0.pt
```

Evaluate and print paired statistical summaries (mean $\pm$ std and 95% $t$-CI vs. `standard_laplacian`) from raw benchmark CSV files:

```bash
python scripts/evaluate.py --results-csv results/raw/two_moons_main.csv
python scripts/evaluate.py --results-csv results/raw/fashion_mnist_results.csv
```

### 4. Run Full Multi-Seed Training & Evaluation Benchmarks

Run individual benchmark stages (using configs in `configs/`):

```bash
python scripts/run_experiments.py --stage pilot
python scripts/run_experiments.py --stage diagnostics
python scripts/run_experiments.py --stage main --workers 4
python scripts/run_experiments.py --stage ablations --workers 4
python scripts/run_experiments.py --stage snapshots
python scripts/run_experiments.py --stage fashion_mnist --workers 4
```

Run a fast end-to-end smoke test (~1–2 minutes) into a temporary directory:

```bash
python scripts/reproduce_paper.py \
  --smoke-test \
  --raw-dir /tmp/swglr_smoke/raw \
  --tables-dir /tmp/swglr_smoke/tables \
  --figures-dir /tmp/swglr_smoke/figures
```

Run the full benchmark suite end-to-end (unit tests, all Two Moons + Fashion-MNIST stages, tables, and figures):

```bash
python scripts/reproduce_paper.py --include-fashion-mnist --workers 4
```
