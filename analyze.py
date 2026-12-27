"""Rebuild the MV-BMR reproduction's early prediction comparisons from per-run means."""

import argparse
import csv
import math
from pathlib import Path
from statistics import mean, stdev

HERE = Path(__file__).resolve().parent
SEEDS = {721644, 721645, 721646}
INPUTS = {
    ("early", "ball", "False"): "Shuttle only",
    ("early", "racket", "False"): "Racket only",
    ("early", "both", "False"): "Shuttle + racket",
}
MODELS = {
    ("early", "both", "True"): "SEPNet reproduction",
    ("mlp", "both", "True"): "MLP",
    ("resnet", "both", "True"): "Residual network",
    ("no_csp_gate", "both", "True"): "No CSP or gate",
    ("no_gate", "both", "True"): "No gate",
}


def load(path):
    labels = {**INPUTS, **MODELS}
    groups = {label: {} for label in labels.values()}
    with path.open(encoding="utf-8", newline="") as stream:
        for row in csv.DictReader(stream):
            label = labels[row["model"], row["modalities"], row["augmentation"]]
            seed, error = int(row["seed"]), float(row["mean_cm"])
            if seed in groups[label] or seed not in SEEDS:
                raise ValueError(f"Unexpected or duplicated seed {seed} for {label}")
            if not math.isfinite(error) or error < 0:
                raise ValueError(f"Invalid distance for {label}, seed {seed}")
            groups[label][seed] = error
    for label, runs in groups.items():
        if runs.keys() != SEEDS:
            raise ValueError(f"Incomplete runs for {label}")
    return groups


def chart(averages):
    """Draw all input conditions on one zero-based scale."""
    rows = [
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 900 310" width="900" height="310" role="img" aria-labelledby="title desc">',
        '<title id="title">Early interception prediction</title>',
        '<desc id="desc">Mean planar error in centimeters. Lower is better. '
        + " / ".join(f"{label} {averages[label]:.2f}" for label in INPUTS.values())
        + '</desc>',
        '<rect width="900" height="310" rx="14" fill="#f4f7fb"/>',
        '<g font-family="Arial, sans-serif" fill="#172e46">',
        '<text x="30" y="40" font-weight="bold" font-size="24">Early interception prediction</text>',
        '<text x="30" y="68" font-size="17" fill="#445970">Mean planar error (cm) · lower is better</text>',
    ]
    for i, label in enumerate(INPUTS.values()):
        error = averages[label]
        width = 550 * error / 250
        y = 95 + 50 * i
        color = "#08786c" if label == "Shuttle + racket" else "#58738e"
        rows.extend([
            f'<text x="30" y="{y + 20}" font-size="18">{label}</text>',
            f'<rect x="215" y="{y}" width="{width:.2f}" height="28" fill="{color}"/>',
            f'<text x="{229 + width:.2f}" y="{y + 20}" font-size="18" font-weight="bold">{error:.2f}</text>',
        ])
    rows += [
        '<path d="M215 85V233" stroke="#71869a"/>',
        '<path d="M30 253H870" stroke="#c7d3de"/>',
        '<text x="30" y="285" font-size="16" fill="#445970">1,000 held-out synthetic flights · 3 seeds · no augmentation</text>',
        '</g></svg>',
    ]
    return "\n".join(rows) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="verify the saved SVG without writing")
    args = parser.parse_args()
    groups = load(HERE / "early.csv")
    averages = {label: mean(runs.values()) for label, runs in groups.items()}
    for title, labels in [
        ("Input ablation / fixed model, no augmentation", INPUTS),
        ("Model ablation / both inputs, lateral augmentation", MODELS),
    ]:
        print(f"\n{title}")
        print(f"{'Condition':24} {'Mean (cm)':>11} {'Seed SD (cm)':>14}")
        for label in labels.values():
            print(f"{label:24} {averages[label]:11.2f} {stdev(groups[label].values()):14.2f}")
    delta = averages["Racket only"] - averages["Shuttle + racket"]
    print(f"\nAdding shuttle observations reduced mean error by {delta:.2f} cm.")
    output = HERE / "inputs.svg"
    svg = chart(averages)
    if args.check:
        if output.read_text(encoding="utf-8") != svg:
            raise SystemExit("Figure differs from the input data. Run analyze.py to rebuild.")
    else:
        output.write_text(svg, encoding="utf-8")


if __name__ == "__main__":
    main()
