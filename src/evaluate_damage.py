"""Measure regrowth: grow from the seed, cut part away, and watch it recover.

The damage cases were fixed before any damage-trained model existed.

Run:  python -m src.evaluate_damage results/damage
Writes damage_eval.json and regrowth.png next to the model.
"""
import json
import statistics
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch

from src.model import CAModel
from src.train import loss_per_sample
from src.utils import circle_masks, grid_coords, make_seed, make_target, to_rgb

GROW_STEPS = 200                  # steps from the seed before damage
AFTER = (0, 50, 100, 200, 400)    # steps after damage at which we measure
TRIALS = 20                       # repeats per damage case


def damage_cases(size):
    """Name -> (TRIALS, size, size) masks, True where cells are erased."""
    x, y = grid_coords(size)
    head_y = -0.25 * 40 / 72      # centre of the flower head on the grid
    fixed = {
        "hole_in_head": x**2 + (y - head_y) ** 2 < 0.15**2,
        "left_half": x < 0,
        "bottom_half": y > 0,
    }
    cases = {name: m.expand(TRIALS, size, size) for name, m in fixed.items()}
    # Same kind of hole as in training, but new positions.
    state = torch.get_rng_state()
    torch.manual_seed(1234)
    cases["random_circle"] = circle_masks(TRIALS, size)
    torch.set_rng_state(state)
    return cases


@torch.no_grad()
def run_case(model, mask, target):
    """Grow TRIALS grids, erase the masked cells, record the error over time."""
    torch.manual_seed(0)
    x = make_seed(batch=len(mask))
    for _ in range(GROW_STEPS):
        x = model(x)
    errors, frames = {"before": loss_per_sample(x, target).tolist()}, [x[0]]
    x = x * ~mask[:, None]
    for step in range(max(AFTER) + 1):
        if step:
            x = model(x)
        if step in AFTER:
            errors[str(step)] = loss_per_sample(x, target).tolist()
            frames.append(x[0])
    return errors, frames


def main(folder):
    folder = Path(folder)
    model = CAModel()
    model.load_state_dict(torch.load(folder / "model.pt", map_location="cpu", weights_only=True))
    target = make_target()
    cases = damage_cases(target.shape[-1])

    result = {"grow_steps": GROW_STEPS, "trials": TRIALS, "torch": torch.__version__, "cases": {}}
    titles = ["before"] + [f"+{s}" for s in AFTER]
    flower = target[3] > 0.1
    fig, axes = plt.subplots(len(cases), len(titles), figsize=(2 * len(titles), 2 * len(cases)))
    for row, (name, mask) in zip(axes, cases.items()):
        errors, frames = run_case(model, mask, target)
        result["cases"][name] = {
            key: {"mean": statistics.mean(v), "median": statistics.median(v), "max": max(v)}
            for key, v in errors.items()
        }
        # How much of the flower each mask removed (random circles can miss it).
        erased = ((mask & flower).sum((1, 2)).float() / flower.sum()).tolist()
        result["cases"][name]["flower_share_erased"] = {"min": min(erased), "max": max(erased)}
        for ax, frame, title in zip(row, frames, titles):
            ax.imshow(to_rgb(frame).permute(1, 2, 0).numpy(), interpolation="nearest")
            ax.set_title(f"{name} {title}", fontsize=8)
            ax.axis("off")
        print(name, {k: f"{v['mean']:.2e}" for k, v in result["cases"][name].items() if "mean" in v}, flush=True)
    fig.tight_layout()
    fig.savefig(folder / "regrowth.png", dpi=150)
    (folder / "damage_eval.json").write_text(json.dumps(result, indent=2))


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "results/damage")
