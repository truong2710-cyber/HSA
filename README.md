# HSA — Harmony Search for Sensor Deployment

Official implementation of **"Striking the perfect balance: Multi-objective optimization for minimizing deployment cost and maximizing coverage with Harmony Search"** (*Journal of Network and Computer Applications*, 2024).

The code finds where to place heterogeneous sensors (two sensing radii, different costs) over an area of interest so that **target coverage is maximised while deployment cost and sensor overlap are minimised**. Experiments run on flat areas and on real terrain (elevation grids for five Vietnamese regions), using a probabilistic sensing model.

## Features

- Harmony Search with HS, GHS, IHS and NGHS improvisation variants
- Four harmony-memory initialisation strategies: `default`, `centroid`, `cell`, `prob`
- Bee Algorithm and Genetic Algorithm baselines
- 3D (terrain-aware) distances using elevation data in `data/`
- Energy-consumption evaluation of the resulting deployments (first-order radio model)
- 2D deployment figures and 3D terrain renderings

## Installation

Requires Python 3.9+.

```bash
git clone https://github.com/truong2710-cyber/HSA.git
cd HSA
python -m venv .venv && source .venv/bin/activate
pip install -e .
```

## Quick start

Run from the repository root (the `data/` folder is resolved relative to it).

```bash
# Reproduce the Bac Giang experiment (10 runs x 60,000 iterations)
bash scripts/run_bacgiang.sh

# Or call the CLI directly; the output directory must not exist yet
python -m hsa.run --W 1000 --H 1000 --radius 50 100 \
    --hmv 100 --hms 50 --cellw 100 --cellh 100 \
    --numrun 10 --iter 60000 --data bacgiang --typeinit default \
    --savedir results/bacgiang

# Bee Algorithm baseline
python -m hsa.run --algo bee --W 1000 --H 1000 --radius 50 100 --hmv 100 \
    --cellw 100 --cellh 100 --numrun 10 --iter 800 --data bacgiang --savedir results/bee
```

Run `python -m hsa.run --help` for all options.

### Outputs

Each run writes into `--savedir`:

| Path | Content |
| --- | --- |
| `log/best_maximum_coverage_ratio.log` | best harmony of every run and mean/std summary (coverage, sensors used, cost, fitness) |
| `log/output<i>.log` | improvement trace of run *i* |
| `plot/fig<i>.png` | deployment of the best harmony of run *i* |

### Energy consumption

```bash
python -m hsa.energy --path results/bacgiang/log/best_maximum_coverage_ratio.log \
    --W 1000 --H 1000 --cellw 100 --cellh 100 --radius 50 100 --data bacgiang --is_3d
```

### Other scripts

```bash
python baselines/genetic_algorithm.py --runs 12 --generations 1000   # GA baseline (50x50 area)
PYTHONPATH=. python examples/plot_sonla_3d.py                        # 3D terrain figure
```

## Repository layout

```
hsa/
  harmony_search.py   Harmony Search optimiser
  bee_algorithm.py    Bee Algorithm baseline
  objective.py        coverage / spacing fitness and sensing model
  dataset.py          terrain loader for data/*.asc
  energy.py           energy-consumption evaluation
  logparse.py         parser for result logs
  visualize.py        2D / 3D plotting
  run.py              command-line entry point
baselines/            Genetic Algorithm baseline
examples/             3D plotting example
scripts/              experiment launchers
data/                 elevation grids (.asc) and area maps (.pdf)
```

## Datasets

`data/` holds 25 m resolution elevation grids (`.asc`) for `hanoi`, `sonla`, `thaibinh`, `bacgiang` and `lamdong`. Use `--data aoi1` or `--data aoi2` for flat 2D areas. A 1000 m x 1000 m square is taken from the bottom-left corner of the grid.

## Known issues

These behaviours are preserved from the original code so published results stay reproducible:

- `hsa/dataset.py`: `z(x, y)` derives *both* grid indices from `x` (`y = int(x / 25)`), so terrain heights ignore `y`. The intended lookup is likely `grid[x_idx][y_idx]`.
- `BeeAlgorithm.run` reports `len(best_bee)` (vector length) rather than the number of used sensors as the "used" count.
- `HarmonySearch._prob_selection` is tuned to a 50x50 area and loops forever if a sampled position has zero acceptance probability.

## Citation

```bibtex
@article{hsa2024,
  title   = {Striking the perfect balance: Multi-objective optimization for minimizing deployment cost and maximizing coverage with Harmony Search},
  journal = {Journal of Network and Computer Applications},
  year    = {2024}
}
```

Please replace the placeholder entry with the final bibliographic details from the publisher.
