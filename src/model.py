"""Neural Cellular Automata update rule.

Follows the model in Mordvintsev et al., "Growing Neural Cellular Automata"
(Distill, 2020), ported to PyTorch from the authors' notebook:
https://github.com/google-research/self-organising-systems/blob/master/notebooks/growing_ca.ipynb

State tensor shape: (batch, channels, height, width).
Channels 0-2 are RGB, channel 3 is alpha, the rest are hidden.
"""
import torch
import torch.nn.functional as F
from torch import nn

CHANNELS = 16
HIDDEN = 128
FIRE_RATE = 0.5       # chance that a cell updates on a given step
ALIVE_THRESHOLD = 0.1


def living_mask(x):
    """True where the cell or one of its 8 neighbours has alpha > 0.1."""
    alpha = x[:, 3:4]
    return F.max_pool2d(alpha, kernel_size=3, stride=1, padding=1) > ALIVE_THRESHOLD


class CAModel(nn.Module):
    """One small network, shared by every cell."""

    def __init__(self, channels=CHANNELS, hidden=HIDDEN, fire_rate=FIRE_RATE):
        super().__init__()
        self.channels = channels
        self.fire_rate = fire_rate

        # Fixed (not learned) filters: the cell itself, and Sobel x and y.
        identity = torch.tensor([[0.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 0.0]])
        sobel_x = torch.tensor([[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]]) / 8.0
        filters = torch.stack([identity, sobel_x, sobel_x.T])[:, None]  # (3, 1, 3, 3)
        # The same 3 filters for every channel: (3 * channels, 1, 3, 3).
        self.register_buffer("filters", filters.repeat(channels, 1, 1, 1))

        # 1x1 convolutions = the same small dense network applied at each cell.
        self.hidden = nn.Conv2d(3 * channels, hidden, kernel_size=1)
        self.out = nn.Conv2d(hidden, channels, kernel_size=1)

        # Same initialisation as the original Keras layers.
        nn.init.xavier_uniform_(self.hidden.weight)
        nn.init.zeros_(self.hidden.bias)
        nn.init.zeros_(self.out.weight)  # the untrained rule changes nothing
        nn.init.zeros_(self.out.bias)

    def perceive(self, x):
        """48 numbers per cell: for each channel, its value, x slope and y slope."""
        return F.conv2d(x, self.filters, padding=1, groups=self.channels)

    def forward(self, x):
        """Advance the grid by one step."""
        alive_before = living_mask(x)

        delta = self.out(F.relu(self.hidden(self.perceive(x))))

        # Each cell updates independently, so there is no global clock.
        fires = torch.rand_like(x[:, :1]) <= self.fire_rate
        x = x + delta * fires

        # A cell survives only if it was alive both before and after the update.
        alive = alive_before & living_mask(x)
        return x * alive


def self_check():
    """Quick CPU checks. Run with: python -m src.model"""
    from src.utils import make_seed

    torch.manual_seed(0)
    model = CAModel()

    n_params = sum(p.numel() for p in model.parameters())
    assert n_params == 8336, n_params  # 48*128+128 + 128*16+16

    # A ramp rising by 1 per column has x slope 1 and y slope 0.
    ramp = torch.arange(8.0).repeat(8, 1).expand(1, CHANNELS, 8, 8)
    seen = model.perceive(ramp)
    assert torch.allclose(seen[0, 1::3, 1:-1, 1:-1], torch.tensor(1.0))
    assert torch.allclose(seen[0, 2::3, 1:-1, 1:-1], torch.tensor(0.0))

    # Zero-initialised output: the untrained rule leaves the seed unchanged.
    seed = make_seed(size=16)
    assert torch.equal(model(seed), seed)

    # With random weights, one step can only reach the seed's 3x3 neighbourhood.
    nn.init.normal_(model.out.weight, std=0.1)
    stepped = model(seed)
    outside = stepped.clone()
    outside[:, :, 7:10, 7:10] = 0
    assert torch.count_nonzero(outside) == 0
    assert not torch.equal(stepped, seed)

    # A grid with no living cell stays empty.
    dead = torch.rand(1, CHANNELS, 16, 16)
    dead[:, 3] = 0
    assert torch.count_nonzero(model(dead)) == 0

    # Gradients reach the weights through several steps.
    x = seed
    for _ in range(8):
        x = model(x)
    x[:, :4].square().mean().backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())
    assert model.out.weight.grad.abs().sum() > 0

    print(f"All model checks passed. Trainable parameters: {n_params}")


if __name__ == "__main__":
    self_check()
