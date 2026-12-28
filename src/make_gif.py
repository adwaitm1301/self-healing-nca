"""Animate one run of the damage-trained model: grow, cut, watch.

Shows two of the fixed cases from src/evaluate_damage.py, one that heals and one
that does not fully. It is a single run for illustration, not a measurement.

Run:  python -m src.make_gif
Writes results/regrowth.gif.
"""
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw  # Pillow is installed with matplotlib

from src.evaluate_damage import GROW_STEPS, damage_cases
from src.model import CAModel
from src.utils import make_seed, to_rgb

ROOT = Path(__file__).resolve().parents[1]
CASES = {"hole_in_head": "hole in head", "left_half": "left half erased"}
AFTER_STEPS = 200
EVERY = 4    # keep every 4th step
SCALE = 4    # pixels per cell


@torch.no_grad()
def main():
    torch.manual_seed(0)
    model = CAModel()
    model.load_state_dict(torch.load(ROOT / "results/damage/model.pt", map_location="cpu", weights_only=True))
    masks = damage_cases(72)
    cut = torch.stack([masks[name][0] for name in CASES])[:, None]

    x = make_seed(batch=len(CASES))
    frames = []
    for step in range(GROW_STEPS + AFTER_STEPS + 1):
        if step:
            x = model(x)
        if step == GROW_STEPS:
            frames.append(draw(x, "grown"))
            x = x * ~cut
        if step % EVERY == 0:
            label = "growing" if step < GROW_STEPS else f"{step - GROW_STEPS} steps after cut"
            frames.append(draw(x, label))

    durations = [60] * len(frames)
    durations[GROW_STEPS // EVERY + 1] = 1200  # pause on the damage
    durations[-1] = 2000
    out = ROOT / "results" / "regrowth.gif"
    frames[0].save(out, save_all=True, append_images=frames[1:], duration=durations, loop=0)
    print(f"Saved {out} ({len(frames)} frames)")


def draw(x, label):
    """The two grids side by side with captions."""
    panels = [to_rgb(grid).permute(1, 2, 0).numpy() for grid in x]
    wide = np.concatenate(panels, axis=1)
    wide = (wide * 255).astype(np.uint8).repeat(SCALE, axis=0).repeat(SCALE, axis=1)
    image = Image.new("RGB", (wide.shape[1], wide.shape[0] + 16), "white")
    image.paste(Image.fromarray(wide), (0, 16))
    pen = ImageDraw.Draw(image)
    for i, name in enumerate(CASES.values()):
        pen.text((i * wide.shape[1] // 2 + 8, 3), f"{name}: {label}", fill="black")
    return image


if __name__ == "__main__":
    main()
