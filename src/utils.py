"""Target image, seed state and display helpers."""
from pathlib import Path

import numpy as np
import torch

TARGET_SIZE = 40
TARGET_PADDING = 16  # empty border, so growth has room
CHANNELS = 16


def make_target(size=TARGET_SIZE, padding=TARGET_PADDING, supersample=4):
    """Draw a flower in code (no downloaded image).

    Returns a float tensor (4, H, W): RGB premultiplied by alpha, then alpha.
    """
    n = size * supersample  # draw large, then average down for soft edges
    coords = (np.arange(n) + 0.5) / n * 2 - 1
    x, y = np.meshgrid(coords, coords)  # y points down
    image = np.zeros((n, n, 4), dtype=np.float32)

    def disc(cx, cy, rx, ry, colour, angle=0.0):
        c, s = np.cos(angle), np.sin(angle)
        u = c * (x - cx) + s * (y - cy)
        v = -s * (x - cx) + c * (y - cy)
        image[(u / rx) ** 2 + (v / ry) ** 2 <= 1] = (*colour, 1.0)

    green = (0.20, 0.65, 0.30)
    disc(0.0, 0.45, 0.07, 0.45, green)                    # stem
    disc(0.27, 0.55, 0.28, 0.12, green, angle=-0.6)       # one leaf
    centre_y = -0.25
    for k in range(5):                                    # five petals
        a = -np.pi / 2 + k * 2 * np.pi / 5
        disc(0.32 * np.cos(a), centre_y + 0.32 * np.sin(a), 0.30, 0.19, (0.90, 0.30, 0.55), angle=a)
    disc(0.0, centre_y, 0.20, 0.20, (1.00, 0.80, 0.15))   # middle

    # Empty pixels are all zero, so this average is already premultiplied.
    image = image.reshape(size, supersample, size, supersample, 4).mean(axis=(1, 3))
    image = np.pad(image, ((padding, padding), (padding, padding), (0, 0)))
    return torch.from_numpy(image.astype(np.float32)).permute(2, 0, 1)


def make_seed(size=TARGET_SIZE + 2 * TARGET_PADDING, batch=1, channels=CHANNELS):
    """Empty grid with one living cell in the middle."""
    x = torch.zeros(batch, channels, size, size)
    x[:, 3:, size // 2, size // 2] = 1.0  # alpha and hidden channels on, RGB off
    return x


def grid_coords(size):
    """x and y of every cell, from -1 to 1. y points down."""
    line = torch.linspace(-1.0, 1.0, size)
    y, x = torch.meshgrid(line, line, indexing="ij")
    return x, y


def circle_masks(n, size):
    """n random discs (True inside), sized and placed as in the original code."""
    x, y = grid_coords(size)
    cx = torch.rand(n, 1, 1) - 0.5  # centre in [-0.5, 0.5]
    cy = torch.rand(n, 1, 1) - 0.5
    r = torch.rand(n, 1, 1) * 0.3 + 0.1  # radius in [0.1, 0.4]
    return (x - cx) ** 2 + (y - cy) ** 2 < r**2


def to_rgb(x):
    """Premultiplied RGBA (..., C, H, W) to an RGB image on a white background."""
    rgb, alpha = x[..., :3, :, :], x[..., 3:4, :, :].clamp(0, 1)
    return (1 - alpha + rgb).clamp(0, 1)


if __name__ == "__main__":
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out = Path(__file__).resolve().parents[1] / "results" / "target.png"
    picture = to_rgb(make_target()).permute(1, 2, 0).numpy()
    picture = picture.repeat(6, axis=0).repeat(6, axis=1)  # enlarge, keeping pixels sharp
    plt.imsave(out, picture)
    print(f"Saved {out}")
