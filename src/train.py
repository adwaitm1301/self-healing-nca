"""Train the NCA to grow the target from one seed, using a sample pool.

Settings follow the authors' notebook for Mordvintsev et al. (Distill, 2020):
https://github.com/google-research/self-organising-systems/blob/master/notebooks/growing_ca.ipynb

The pool keeps finished grids and reuses them as starting points, so the rule
also has to keep a grown pattern stable, not only build it.

Run from the repository root:  python -m src.train --out results/growth
Running the same command again resumes from the last checkpoint.

With --damage-n 3, holes are cut in some grids during training so the rule
also has to repair them (the article's "regenerating" experiment).
"""
import argparse
import csv
import json
import os
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch

from src.model import CAModel
from src.utils import circle_masks, make_seed, make_target, to_rgb

EVAL_STEPS = (64, 96, 200, 500)  # grow from the seed for this many steps


class SamplePool:
    """A fixed-size store of grid states, kept on the CPU."""

    def __init__(self, states):
        self.states = states

    def sample(self, n):
        index = torch.randperm(len(self.states))[:n]
        return index, self.states[index].clone()

    def commit(self, index, states):
        self.states[index] = states.detach().cpu()


def loss_per_sample(x, target):
    """Mean squared error between the grid's RGBA channels and the target."""
    return (x[:, :4] - target).square().mean(dim=(1, 2, 3))


def train_step(model, optimizer, pool, seed, target, args, device):
    index, x = pool.sample(args.batch)
    x = x.to(device)

    # Worst first; restart the worst one from the seed so growth is not forgotten.
    with torch.no_grad():
        order = loss_per_sample(x, target).argsort(descending=True)
    index, x = index[order.cpu()], x[order]
    x[:1] = seed
    # Cut a random hole in the best grids (they sit at the end after sorting).
    if args.damage_n:
        holes = circle_masks(args.damage_n, x.shape[-1]).to(device)
        x[-args.damage_n:] *= ~holes[:, None]

    for _ in range(int(torch.randint(args.min_rollout, args.max_rollout, ()))):
        x = model(x)
    loss = loss_per_sample(x, target).mean()

    optimizer.zero_grad()
    loss.backward()
    # Scale each weight tensor's gradient to length 1, as in the original code.
    for p in model.parameters():
        p.grad /= p.grad.norm() + 1e-8
    optimizer.step()

    pool.commit(index, x)
    return loss.item()


@torch.no_grad()
def evaluate(model, seed, target):
    """Grow one seed and record the error and picture at each of EVAL_STEPS."""
    # Fixed random numbers for the fire mask, without disturbing training's.
    with torch.random.fork_rng(devices=[seed.device] if seed.is_cuda else []):
        torch.manual_seed(0)
        x, errors, frames = seed.clone(), {}, []
        for step in range(1, max(EVAL_STEPS) + 1):
            x = model(x)
            if step in EVAL_STEPS:
                errors[step] = loss_per_sample(x, target).item()
                frames.append(to_rgb(x[0]).permute(1, 2, 0).cpu().numpy())
    return errors, frames


def save_plots(out, losses, model, seed, target):
    with open(out / "loss.csv", "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["step", "loss"])
        writer.writerows(enumerate(losses, start=1))

    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(range(1, len(losses) + 1), losses, linewidth=0.8)
    ax.set(xlabel="training step", ylabel="MSE loss (log scale)", yscale="log", title="Training loss")
    fig.tight_layout()
    fig.savefig(out / "loss.png", dpi=150)
    plt.close(fig)

    errors, frames = evaluate(model, seed, target)
    fig, axes = plt.subplots(1, len(frames), figsize=(3 * len(frames), 3.2))
    for ax, frame, step in zip(axes, frames, EVAL_STEPS):
        ax.imshow(frame, interpolation="nearest")
        ax.set_title(f"{step} steps")
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(out / "growth.png", dpi=150)
    plt.close(fig)
    return errors


def save_checkpoint(path, model, optimizer, scheduler, pool, losses, seconds):
    state = {
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "scheduler": scheduler.state_dict(),
        "pool": pool.states,
        "losses": losses,
        "seconds": seconds,
        "rng": torch.get_rng_state(),
        "cuda_rng": torch.cuda.get_rng_state() if torch.cuda.is_available() else None,
    }
    # Write to a temporary file first, so a disconnect cannot leave half a file.
    torch.save(state, path.with_suffix(".tmp"))
    os.replace(path.with_suffix(".tmp"), path)


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--out", default="results/growth")
    p.add_argument("--steps", type=int, default=8000, help="total training steps")
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--pool-size", type=int, default=1024)
    p.add_argument("--damage-n", type=int, default=0, help="grids per batch that get a hole")
    p.add_argument("--min-rollout", type=int, default=64)
    p.add_argument("--max-rollout", type=int, default=96, help="exclusive")
    p.add_argument("--lr", type=float, default=2e-3)
    p.add_argument("--lr-drop-step", type=int, default=2000, help="lr is divided by 10 here")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--save-every", type=int, default=200)
    p.add_argument("--log-every", type=int, default=50)
    return p.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(args.seed)

    target = make_target().to(device)
    seed = make_seed().to(device)
    model = CAModel().to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    scheduler = torch.optim.lr_scheduler.MultiStepLR(optimizer, [args.lr_drop_step], gamma=0.1)
    pool = SamplePool(make_seed(batch=args.pool_size))
    losses, seconds = [], 0.0

    checkpoint = out / "checkpoint.pt"
    if checkpoint.exists():
        state = torch.load(checkpoint, map_location="cpu", weights_only=True)
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        pool.states, losses, seconds = state["pool"], state["losses"], state["seconds"]
        torch.set_rng_state(state["rng"])
        if device.type == "cuda" and state["cuda_rng"] is not None:
            torch.cuda.set_rng_state(state["cuda_rng"])
        print(f"Resumed from step {len(losses)}")

    name = torch.cuda.get_device_name() if device.type == "cuda" else "CPU"
    print(f"Training on {name} up to step {args.steps}", flush=True)
    start = time.time()

    while len(losses) < args.steps:
        loss = train_step(model, optimizer, pool, seed, target, args, device)
        scheduler.step()
        step = len(losses) + 1
        if not torch.isfinite(torch.tensor(loss)):
            raise RuntimeError(f"Loss became {loss} at step {step}. Stopping.")
        losses.append(loss)
        if step % args.log_every == 0:
            print(f"step {step:5d}  loss {loss:.5f}  {time.time() - start:.0f}s", flush=True)
        if step % args.save_every == 0 and step < args.steps:
            save_checkpoint(checkpoint, model, optimizer, scheduler, pool, losses, seconds + time.time() - start)
            save_plots(out, losses, model, seed, target)

    seconds += time.time() - start
    save_checkpoint(checkpoint, model, optimizer, scheduler, pool, losses, seconds)
    errors = save_plots(out, losses, model, seed, target)
    torch.save(model.state_dict(), out / "model.pt")

    # Everything needed to trace a number in the README back to this run.
    summary = {
        "steps": len(losses),
        "mean_loss_last_100_steps": sum(losses[-100:]) / len(losses[-100:]),
        "mse_growing_from_seed": errors,
        "train_seconds": round(seconds),
        "device": name,
        "torch": torch.__version__,
        "settings": vars(args),
    }
    (out / "run.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
