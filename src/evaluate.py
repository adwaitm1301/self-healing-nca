"""Check a trained model: grow from one seed with several random update orders.

Run:  python -m src.evaluate results/growth
Writes eval.json next to the model.
"""
import json
import statistics
import sys
from pathlib import Path

import torch

from src.model import CAModel
from src.train import loss_per_sample
from src.utils import make_seed, make_target

SEEDS = range(5)
STEPS = (64, 96, 200, 500, 1000, 2000)


@torch.no_grad()
def main(folder):
    folder = Path(folder)
    model = CAModel()
    model.load_state_dict(torch.load(folder / "model.pt", map_location="cpu", weights_only=True))
    target = make_target()

    errors = {step: [] for step in STEPS}
    for seed in SEEDS:
        torch.manual_seed(seed)  # decides which cells fire at each step
        x = make_seed()
        for step in range(1, max(STEPS) + 1):
            x = model(x)
            if step in errors:
                errors[step].append(loss_per_sample(x, target).item())

    result = {
        "seeds": len(SEEDS),
        "device": "cpu",
        "torch": torch.__version__,
        "mse_after_steps": {
            str(step): {"mean": statistics.mean(v), "min": min(v), "max": max(v)}
            for step, v in errors.items()
        },
    }
    (folder / "eval.json").write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "results/growth")
