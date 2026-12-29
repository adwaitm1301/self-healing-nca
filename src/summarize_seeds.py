"""Compare training with and without damage across training seeds 0, 1 and 2.

How to read it, fixed before seeds 1 and 2 were trained: a difference counts as
consistent only if all three seeds agree on which setting has the lower error.

Run:  python -m src.summarize_seeds
Reads each damage_eval.json and writes results/seeds/summary.md.
"""
import json
from decimal import ROUND_DOWN, Decimal
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1] / "results"
SEEDS = (0, 1, 2)
CASES = {
    "hole_in_head": "Hole in the flower head",
    "random_circle": "Random circle",
    "bottom_half": "Bottom half erased",
    "left_half": "Left half erased",
}


def cut(value):
    """Three significant digits, cut rather than rounded."""
    d = Decimal(repr(value))
    e = d.adjusted()
    return f"{d.scaleb(-e).quantize(Decimal('0.01'), rounding=ROUND_DOWN)}e{e}"


def load(setting, seed):
    folder = ROOT / setting if seed == 0 else ROOT / "seeds" / f"{setting}_seed{seed}"
    return json.loads((folder / "damage_eval.json").read_text())["cases"]


def main():
    runs = {(s, n): load(s, n) for s in ("growth", "damage") for n in SEEDS}
    lines = [
        "Error 400 steps after the cut, 20 trials per model. Values are for training seeds 0 / 1 / 2.",
        "",
        "| Damage | Measure | without damage training | with damage training | Lower error in all 3 seeds |",
        "|---|---|---|---|---|",
    ]
    for case, label in CASES.items():
        for measure in ("median", "mean", "max"):
            without = [runs["growth", n][case]["400"][measure] for n in SEEDS]
            with_ = [runs["damage", n][case]["400"][measure] for n in SEEDS]
            if all(a > b for a, b in zip(without, with_)):
                verdict = "with damage"
            elif all(a < b for a, b in zip(without, with_)):
                verdict = "without damage"
            else:
                verdict = "seeds disagree"
            name = "worst" if measure == "max" else measure
            lines.append(
                f"| {label} | {name} | {' / '.join(map(cut, without))} | "
                f"{' / '.join(map(cut, with_))} | {verdict} |"
            )
    text = "\n".join(lines) + "\n"
    (ROOT / "seeds" / "summary.md").write_text(text, newline="\n")
    print(text)


if __name__ == "__main__":
    main()
