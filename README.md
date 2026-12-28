# Self-Healing Neural Cellular Automata

**Status: in progress.** The model (`src/model.py`, 8,336 trainable parameters), the target image and the training loop (`src/train.py`) are written. The full training run has not been done yet, so there are no results.

![Target image: a flower drawn in code](results/target.png)

The target the model will learn to grow (drawn by `src/utils.py`, not a model output).

Check it yourself:

```
pip install -r requirements.txt
python -m src.model
```

## Goal

Reproduce the core result of *Growing Neural Cellular Automata* (Mordvintsev et al., 2020): one small neural rule, shared by every cell, that grows a target image from a single seed cell and regrows it after damage. After that, run one small experiment of my own and build a click-to-erase browser demo.

## Training

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/adwaitm1301/self-healing-nca/blob/main/notebooks/train_colab.ipynb)

Choose a T4 GPU, then run all cells. Or run it directly:

```
python -m src.train --out results/growth
```

Each step takes 8 grids from a pool of 1024, restarts the worst one from the seed, runs 64 to 95 updates, and compares the result with the target. The settings follow the authors' [notebook](https://github.com/google-research/self-organising-systems/blob/master/notebooks/growing_ca.ipynb). Damage is not applied yet.

## Planned layout

| Path | Contents |
|---|---|
| `src/` | model, training loop, helpers |
| `notebooks/train_colab.ipynb` | training on a free Colab GPU |
| `results/` | plots, GIFs, results table |
| `demo/` | browser demo |
| `docs/defense_sheet.md` | questions and answers about the design |

## Limitations

- Nothing has been trained or measured yet.
- The target is a simple flower drawn in code, not one of the emoji used in the article, so results are not directly comparable with the article's.
- This is a reproduction of published work, not a new method.

## References

- A. Mordvintsev, E. Randazzo, E. Niklasson, M. Levin. *Growing Neural Cellular Automata*. Distill, 2020. <https://distill.pub/2020/growing-ca>
- E. Pajouheshgar, Y. Xu, A. Abbasi, A. Mordvintsev, W. Jakob, S. Süsstrunk. *Neural Cellular Automata: From Cells to Pixels*. 2025. <https://arxiv.org/abs/2506.22899>
- M. Spitznagel, J. Keuper. *A New Kind of Network? Review and Reference Implementation of Neural Cellular Automata*. 2026. <https://arxiv.org/abs/2604.24990>

Possible future work (not implemented here):

- H. Kim, E. Pajouheshgar, S. Süsstrunk, W. Jakob, J. Park. *Neural Particle Automata: Learning Self-Organizing Particle Dynamics*. 2026. <https://arxiv.org/abs/2601.16096>
