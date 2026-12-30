# LUL-Theory-Validation-Experiments

Code and data for Section 7.3 and Appendix E of the paper "Learning to Uplift a Human Learner" ([LUL-Theory-Paper](https://github.com/meno-sh/LUL-Theory-Paper)).

The experiments train a small assistant with the three training rewards of the paper. They then measure the learning gap, which is the utility lost because of the wrong beliefs of the learner. There are four environments and 13 pairs of an environment and a learner.

## Setup

You need Python 3.10 or later and `gcc`. The simulator is written in C and compiles at its first use.

```bash
pip install -e ".[test]"
export OPENBLAS_NUM_THREADS=1   # the code uses one process for each core
```

## Results from the saved data

```bash
python -m lul_experiments.summary    # numbers in the text of the paper
python -m lul_experiments.figures    # Figures 2 to 8, written to figures/
python -m lul_experiments.figures.jmlr    # Figures 2 to 5 of the JMLR version, with larger text
pytest                               # checks the simulator, the data, and the numbers
```

| Figure | File in `figures/` | Code | Data |
|---|---|---|---|
| 1 | `environments.pdf` | `figures/environments.tex` | none |
| 2 | `learning-gap.pdf` | `figures/learning_gap.py` | `training/main.csv`, `training/mixed_learners.csv`, `evaluation.npz` |
| 3 | `gap-by-round.pdf` | `figures/gap_by_round.py` | `evaluation.npz` |
| 4 | `reward-weights.pdf` | `figures/reward_weights.py` | `training/weights.csv` |
| 5 | `learned-model.pdf` | `figures/learned_model.py` | `learned_model/` |
| 6 | `evidence-distance.pdf` | `figures/evidence_distance.py` | `training/main.csv` |
| 7 | `environment-parameters.pdf` | `figures/sweeps.py` | `training/parameters.csv` |
| 8 | `inverse-temperature.pdf` | `figures/sweeps.py` | `training/inverse_temperature.csv` |

The files `*-jmlr.*` in `figures/` are the figures of the JMLR version. `figures/environments-jmlr.tex` is the source of its Figure 1.

The Python files are in `lul_experiments/`, and the data files are in `data/`. Figures 4, 5, 7 and 8 also use the learning gap of the copy policy in `evaluation.npz`.

## New training runs

Each command replaces the saved data of its study. The times are approximate, for 16 cores.

| Command | Assistants | Time |
|---|---|---|
| `python -m lul_experiments.study main` | 2,600 | 8 min |
| `python -m lul_experiments.study mixed_learners` | 400 | 2 min |
| `python -m lul_experiments.study weights` | 1,820 | 8 min |
| `python -m lul_experiments.study parameters inverse_temperature` | 3,120 | 18 min |
| `python -m lul_experiments.study further_starts` | 40 | 1 min |
| `python -m lul_experiments.learned_model_study networks` | 195 networks | 2 min |
| `python -m lul_experiments.learned_model_study assistants` | 1,820 | 60 min |
| `python -m lul_experiments.evaluation` | none | 1 min |

Run `evaluation` after `main` or `mixed_learners`, because it uses their assistants. Another processor or compiler can change the rounding errors, and the training can then end at different policies.

## Files

- `lul_experiments/simulator/core.h` contains the environments, the learners, and the assistant policy.
- `lul_experiments/simulator/true_learner.c` simulates rollouts and computes the training rewards.
- `lul_experiments/simulator/learned_model.c` does the same with a network as the model of the learner.
- `lul_experiments/simulation.py` calls the simulator and trains one assistant with CMA-ES.
- `lul_experiments/study.py` defines all studies with the true learner.
- `lul_experiments/evaluation.py` evaluates the copy policy and the selected assistants.
- `lul_experiments/learned_model.py` and `learned_model_study.py` contain the study with the network.

## Data

Each row of `data/training/*.csv` is one trained assistant.

| Columns | Meaning |
|---|---|
| `environment`, `rule` | the pair; "all rules" means that one assistant serves the learners of all six rules |
| `weight_R1`, `weight_R2`, `weight_R3`, `weight_utility` | weights of the training objective |
| `start` | number of the random start |
| `parameter`, `value` | varied parameter, empty for the defaults |
| `w1` to `w5` | parameters of the assistant policy |
| `selection_*` | means over 4,000 rollouts that select the best of five starts |
| `test_*` | means over 4,000 further rollouts, used in the figures |

The measures are the penalties of the three training rewards (`satisfaction`, `simplicity`, `self_correction`), the learning gap (`gap`), the mean utility loss against the best option (`loss`), and the share of rounds with all evidence revealed (`all_revealed`). A penalty is the negative of its training reward. All means are over the last 64 of 160 rounds.

In `data/learned_model/`, `networks.npz` contains the 195 networks, `networks.csv` describes their data sets, and `assistants.csv` contains the trained assistants. There, `selection_*` comes from rollouts with the network, and `test_*` comes from 2,000 rollouts with the true learner. The function `evaluate` in `evaluation.py` describes the arrays in `evaluation.npz`.
