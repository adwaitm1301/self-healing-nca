# Self-Healing Neural Cellular Automata

**Status: in progress.** The repository is set up. No model has been written or trained yet, so there are no results.

## Goal

Reproduce the core result of *Growing Neural Cellular Automata* (Mordvintsev et al., 2020): one small neural rule, shared by every cell, that grows a target image from a single seed cell and regrows it after damage. After that, run one small experiment of my own and build a click-to-erase browser demo.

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
- This is a reproduction of published work, not a new method.

## References

- A. Mordvintsev, E. Randazzo, E. Niklasson, M. Levin. *Growing Neural Cellular Automata*. Distill, 2020. <https://distill.pub/2020/growing-ca>
- E. Pajouheshgar, Y. Xu, A. Abbasi, A. Mordvintsev, W. Jakob, S. Süsstrunk. *Neural Cellular Automata: From Cells to Pixels*. 2025. <https://arxiv.org/abs/2506.22899>
- M. Spitznagel, J. Keuper. *A New Kind of Network? Review and Reference Implementation of Neural Cellular Automata*. 2026. <https://arxiv.org/abs/2604.24990>

Possible future work (not implemented here):

- H. Kim, E. Pajouheshgar, S. Süsstrunk, W. Jakob, J. Park. *Neural Particle Automata: Learning Self-Organizing Particle Dynamics*. 2026. <https://arxiv.org/abs/2601.16096>
