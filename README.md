# Self-Healing Neural Cellular Automata

**Status: in progress.** Growth from a single seed is trained and measured. Damage and regrowth are not trained or tested yet, and there is no browser demo yet.

## Goal

Reproduce the core result of *Growing Neural Cellular Automata* (Mordvintsev et al., 2020): one small neural rule, shared by every cell, that grows a target image from a single seed cell and regrows it after damage. After that, run one small experiment of my own and build a click-to-erase browser demo.

## Results: growth (no damage in training)

![The trained rule growing the flower from one seed](results/growth/growth.png)

Grown from one seed cell by the trained model.

Mean squared error against the target (RGBA, lower is better), for one trained model and 5 random update orders:

| CA steps | mean | min | max |
|---|---|---|---|
| 64 | 1.72e-4 | 9.67e-5 | 2.48e-4 |
| 96 | 2.00e-5 | 9.29e-6 | 2.73e-5 |
| 200 | 2.54e-6 | 2.43e-6 | 2.79e-6 |
| 500 | 2.25e-6 | 2.24e-6 | 2.26e-6 |
| 1000 | 2.24e-6 | 2.24e-6 | 2.24e-6 |
| 2000 | 2.24e-6 | 2.24e-6 | 2.24e-6 |

Numbers are cut to 3 significant digits; exact values are in [`eval.json`](results/growth/eval.json). The pattern was still on target at 2000 steps, although training rollouts were only 64 to 95 steps long (the sample pool lets training states run longer than one rollout).

![Training loss](results/growth/loss.png)

The run (code at commit `557c0e8`): 8000 training steps in 1876 seconds on a Tesla T4, seed 0. Mean training loss over the last 100 steps: 8.79e-6. Settings and raw data: [`run.json`](results/growth/run.json), [`loss.csv`](results/growth/loss.csv).

Check the trained model yourself (CPU is enough):

```
pip install -r requirements.txt
python -m src.evaluate results/growth
```

## Target

![Target image: a flower drawn in code](results/target.png)

Drawn by `src/utils.py`; this is not a model output.

## Training

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/adwaitm1301/self-healing-nca/blob/main/notebooks/train_colab.ipynb)

Choose a T4 GPU, then run all cells. Or run it directly:

```
python -m src.train --out results/growth
```

Each step takes 8 grids from a pool of 1024, restarts the worst one from the seed, runs 64 to 95 updates, and compares the result with the target. With `--damage-n 3` it also cuts a random circular hole in the three best grids of each batch. The settings follow the authors' [notebook](https://github.com/google-research/self-organising-systems/blob/master/notebooks/growing_ca.ipynb).

## Planned layout

| Path | Contents |
|---|---|
| `src/` | model, training loop, helpers |
| `notebooks/train_colab.ipynb` | training on a free Colab GPU |
| `results/` | plots, GIFs, results table |
| `demo/` | browser demo |
| `docs/defense_sheet.md` | questions and answers about the design |

## Limitations

- One training run, with one random seed and one target. Another run may behave differently.
- The target is a simple flower drawn in code, not one of the article's emoji, so the numbers are not comparable with the article.
- Damage was not used in training and regrowth has not been tested. "Self-healing" is the goal, not yet a result.
- Stability was checked up to 2000 steps only.
- The random update orders differ only in which cells fire; the start is always the same single seed.
- This is a reproduction of published work, not a new method.

## References

- A. Mordvintsev, E. Randazzo, E. Niklasson, M. Levin. *Growing Neural Cellular Automata*. Distill, 2020. <https://distill.pub/2020/growing-ca>
- E. Pajouheshgar, Y. Xu, A. Abbasi, A. Mordvintsev, W. Jakob, S. Süsstrunk. *Neural Cellular Automata: From Cells to Pixels*. 2025. <https://arxiv.org/abs/2506.22899>
- M. Spitznagel, J. Keuper. *A New Kind of Network? Review and Reference Implementation of Neural Cellular Automata*. 2026. <https://arxiv.org/abs/2604.24990>

Possible future work (not implemented here):

- H. Kim, E. Pajouheshgar, S. Süsstrunk, W. Jakob, J. Park. *Neural Particle Automata: Learning Self-Organizing Particle Dynamics*. 2026. <https://arxiv.org/abs/2601.16096>
