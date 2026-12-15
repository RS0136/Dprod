# D_prod: an alone-referenced, level-resolved deviation for organisms that share a medium

Code, configuration and result summaries for computing $D_{\mathrm{prod}}$, a measure of
orthogonality between organisms that share a medium. The deviation of each member is taken relative to
its **alone** (monoculture) reference, over the **product** of all members' activity ranges, resolved by
**organisational level**, **coalition** and **initialisation protocol**.

All dynamical results are simulations. The only empirical measurements are the public colony counts in
`data/E8/` (see [`data/README.md`](data/README.md)).

## Repository layout

| Path | Content |
|---|---|
| `dprod/` | the measure (`measure.py`), protocols and runner (`protocols.py`), closed forms (`closedform.py`), coalition graph (`graph.py`), search (`search.py`), and the models: `models/tier0.py` (chemostat community), `hostaware.py` (host-aware cell, Weiße et al. 2015), `structured.py` (structured populations), `sbml.py` (BioModels receivers) |
| `experiments/` | one script per experiment (`E0`–`E8`), the judging script (`judge.py`), post-hoc analyses (`R_*.py`) and figure scripts (`make_figures.py`, `make_biosystems_figures.py`) |
| `config/` | default parameters (`defaults.yaml`) and the predictions fixed before the experiments were run (`predictions.yaml`) |
| `results/` | JSON summaries written by the experiment scripts; `verdicts.md` / `verdicts.json` are written by `judge.py`; `R/` holds the post-hoc analyses |
| `figures/` | PNG figures written by the experiment and figure scripts |
| `tests/` | unit and regression tests |
| `data/` | third-party SBML models and public datasets ([`data/README.md`](data/README.md)) |

## Installation

Python 3.12. The exact package versions used to produce the results are pinned in `requirements.txt`.

```bash
python3.12 -m venv .venv
.venv/bin/pip install -r requirements.txt
```

## Tests

```bash
PYTHONPATH=. .venv/bin/python -m pytest tests -q
```

## Reproducing the results

Each script writes into `results/` (and `figures/`) under the repository root. The commands below are
run from `experiments/`.

```bash
cd experiments
for e in E0_bridge E1_tier0 E1_tier1 E1_tier3 E2_matrix E3_profiles E5_distribution E6_protocols E7_robustness E8_public_data; do ../.venv/bin/python $e.py; done
../.venv/bin/python E4_multibody.py a && ../.venv/bin/python E4_multibody.py b && ../.venv/bin/python E4_multibody.py c
../.venv/bin/python E4_additive_small.py && ../.venv/bin/python E4_tier1_design.py
../.venv/bin/python R_review.py twin sens h2b sobol t0mech turbido comm && ../.venv/bin/python R_classify.py
../.venv/bin/python R_biosystems.py && ../.venv/bin/python R_catalytic.py && ../.venv/bin/python R_major_analyses.py floor tier3 stringent bounded catstr table3abs
../.venv/bin/python judge.py
../.venv/bin/python make_figures.py && ../.venv/bin/python make_biosystems_figures.py
```

- The number of worker processes is set by `DPROD_NJOBS` (default 18). On 20 cores the longest scripts are
  `E4_multibody.py b` (about 49 min), `E2_matrix.py` (about 42 min) and `E3_profiles.py` (about 19 min).
- Seeds are fixed in the scripts; reruns reproduce the summaries to within integrator tolerance.
- `DPROD_PAPER=1 make_figures.py` and `make_biosystems_figures.py` write publication-style vector figures
  to `paper/figures/` (created on demand; the manuscript sources themselves are not part of this repository).

## Pre-specified predictions

`config/predictions.yaml` was written before the experiments were run (saved locally; it was not deposited
in an external time-stamped registry). `judge.py` evaluates each of the 22 pre-specified tests from the
result files, states whether it is a check of a structural statement / model construction or a falsifiable
prediction, and reports both the literal ("as written") and the post-hoc ("later reading") verdicts.
Thresholds set in `judge.py` rather than in `predictions.yaml` are listed at the top of `judge.py`.

Code comments and `results/verdicts.md` are written in Japanese.

## Licence

The code in this repository is released under the [BSD 3-Clause License](LICENSE).
The third-party files in `data/` keep their original licences (BioModels: CC0 1.0;
Piccardi et al. 2019 datasets: CC BY 4.0); see [`data/README.md`](data/README.md).
