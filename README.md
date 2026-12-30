# Self-Healing Neural Cellular Automata

A tiny neural rule, shared by every cell, grows a flower from one seed cell and repairs some kinds of damage, but not all of them.

![The damage-trained model regrowing after two kinds of cut](results/regrowth.gif)

One run of the damage-trained model on two of the test cases, made by `python -m src.make_gif`. After the left half is erased the flower looks close to the original, but the measured error stays well above the level before damage.

- [Try the demo](#try-the-demo)
- [Regrowth results](#results-regrowth-damage-in-training)
- [My experiment: with vs without damage](#my-experiment-training-with-vs-without-damage)
- [Limitations](#limitations)
- [Questions and answers about the design](docs/defense_sheet.md)

## Try the demo

**Live demo:** <https://adwait.site/self-healing-nca> (runs the damage-trained model, nothing to install).

Download or clone this repository and open `demo/index.html` in a web browser. No install or server is needed. Or serve the folder and visit <http://localhost:8000>:

```
python -m http.server --directory demo
```

Click or drag on the flower to erase cells, use the buttons to cut away a half, and switch between the models trained with and without damage. The page runs the update rule in plain JavaScript ([`nca.js`](demo/nca.js)) with the trained weights, rebuilt by `python -m src.export_demo`. What you see in it is one random run, not a measurement.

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

## Results: regrowth (damage in training)

This model was trained like the one above, but each batch also had a random circular hole cut into its three best grids.

![Damage and regrowth, first trial of each case](results/damage/regrowth.png)

Each row shows the first of 20 trials: grown for 200 steps, damaged, then left to run. The first random circle happens to miss the flower, so the last row shows no visible damage.

Mean squared error against the target over 20 trials per case (before damage, the median was 1.88e-5):

| Damage | Flower pixels erased | median, just after | median, +400 steps | mean, +400 steps | worst, +400 steps |
|---|---|---|---|---|---|
| Hole in the flower head | 19% | 1.04e-2 | 1.78e-5 | 1.78e-5 | 1.79e-5 |
| Left half erased | 44% | 1.81e-2 | 1.30e-3 | 1.45e-3 | 3.47e-3 |
| Bottom half erased | 40% | 1.25e-2 | 4.63e-5 | 5.46e-4 | 4.76e-3 |
| Random circle | 0 to 78% | 9.44e-3 | 1.78e-5 | 2.41e-4 | 4.13e-3 |

- **Hole in the head:** all 20 trials returned to about the error before damage.
- **Bottom half and random circle:** the typical (median) trial recovered well, but the mean and worst values show that some trials did not. Some random circles miss the flower, which makes that row look better.
- **Left half:** regrowth is incomplete. The median error stays far above the level before damage.

The damage cases were fixed in [`evaluate_damage.py`](src/evaluate_damage.py) before this model was trained. Exact values are in [`damage_eval.json`](results/damage/damage_eval.json).

![Training loss with damage](results/damage/loss.png)

The run (code at commit `906214f`): 8000 training steps in 1718 seconds on a Tesla T4, seed 0. Mean training loss over the last 100 steps: 1.38e-4. Settings and raw data: [`run.json`](results/damage/run.json), [`loss.csv`](results/damage/loss.csv).

```
python -m src.evaluate_damage results/damage
```

## My experiment: training with vs without damage

**Question:** does cutting holes during training make the rule better at repairing itself?

Both models use the same code, seed and settings; the only chosen difference is the holes. Both got the same four damage tests. Error 400 steps after the cut, over 20 trials per case:

| Damage | Damage in training | median | mean | worst |
|---|---|---|---|---|
| Hole in the flower head | without | 3.69e-6 | 1.30e-3 | 3.43e-3 |
| Hole in the flower head | with | 1.78e-5 | 1.78e-5 | 1.79e-5 |
| Random circle | without | 2.25e-6 | 7.40e-3 | 3.90e-2 |
| Random circle | with | 1.78e-5 | 2.41e-4 | 4.13e-3 |
| Bottom half erased | without | 5.16e-3 | 9.39e-3 | 2.60e-2 |
| Bottom half erased | with | 4.63e-5 | 5.46e-4 | 4.76e-3 |
| Left half erased | without | 2.22e-6 | 7.84e-5 | 1.52e-3 |
| Left half erased | with | 1.30e-3 | 1.45e-3 | 3.47e-3 |

Before any damage, the median error was 2.53e-6 without damage training and 1.88e-5 with it.

**What I found**

- **Fewer bad failures in three cases.** For the head hole, random circle and bottom half, damage training gave a lower mean and a lower worst case. Without it, at least one random-circle trial ended with an error equal to that of an empty grid (3.90e-2): the flower was gone.
- **Bottom half is the clearest win.** The median is also far lower with damage training.
- **Not better in the typical trial for holes.** For the head hole and random circle, the model trained *without* damage has the lower median. It usually heals them, and ends closer to the target, but sometimes fails badly.
- **Left half is worse with damage training.** Median, mean and worst case are all higher than without it.
- **It costs accuracy.** With damage training the error before any damage is higher.

So in this run, damage training mostly bought reliability, not a better result every time. I have not tested why the left half got worse. With one training run per setting, any of these differences could change with another seed.

Pictures (first trial of each case): [without](results/growth/regrowth.png), [with](results/damage/regrowth.png). Exact values: [without](results/growth/damage_eval.json), [with](results/damage/damage_eval.json). To repeat the tests:

```
python -m src.evaluate_damage results/growth
python -m src.evaluate_damage results/damage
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

## Layout

| Path | Contents |
|---|---|
| `src/` | model, training, evaluation, GIF and demo export |
| `notebooks/train_colab.ipynb` | training on a free Colab GPU |
| `results/` | plots, GIFs, results table |
| `demo/` | browser demo |
| `docs/defense_sheet.md` | questions and answers about the design |

## Limitations

- One training run per setting, with one random seed and one target. Another run may behave differently.
- The target is a simple flower drawn in code, not one of the article's emoji, so the numbers are not comparable with the article.
- Self-healing is partial: the left-half cut does not fully recover, and some trials of other cases fail. Damage was tested up to 400 steps after the cut only.
- Training used circular holes only.
- Stability without damage was checked up to 2000 steps only.
- The random update orders differ only in which cells fire; the start is always the same single seed.
- This is a reproduction of published work, not a new method.

## References

- A. Mordvintsev, E. Randazzo, E. Niklasson, M. Levin. *Growing Neural Cellular Automata*. Distill, 2020. <https://distill.pub/2020/growing-ca>
- E. Pajouheshgar, Y. Xu, A. Abbasi, A. Mordvintsev, W. Jakob, S. Süsstrunk. *Neural Cellular Automata: From Cells to Pixels*. 2025. <https://arxiv.org/abs/2506.22899>
- M. Spitznagel, J. Keuper. *A New Kind of Network? Review and Reference Implementation of Neural Cellular Automata*. 2026. <https://arxiv.org/abs/2604.24990>

Possible future work (not implemented here):

- H. Kim, E. Pajouheshgar, S. Süsstrunk, W. Jakob, J. Park. *Neural Particle Automata: Learning Self-Organizing Particle Dynamics*. 2026. <https://arxiv.org/abs/2601.16096>
