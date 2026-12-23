"""Plot the four material-point CSVs. The C++ build does not require matplotlib."""
import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def columns(path):
    with path.open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    return {name: [float(row[name]) for row in rows] for name in rows[0]}


def plot(directory, output):
    fig, axes = plt.subplots(2, 2, figsize=(10, 6), layout="constrained")
    cases = (
        ("ramp_hold", "Axial strain ramp and hold", "Stress (MPa)",
         (("sigma11_MPa", "Composite $\\sigma_{11}$"), ("matrix_sigma11_MPa", "Matrix"),
          ("inclusion_sigma11_MPa", "Inclusion"))),
        ("free_heating", "Free expansion and hold", "Stress (MPa)",
         (("sigma11_MPa", "Composite $\\sigma_{11}$"), ("matrix_p_MPa", "Matrix mean normal"),
          ("inclusion_p_MPa", "Inclusion mean normal"))),
        ("constrained_cycle", "Constrained heat, hold and cool", "Stress (MPa)",
         (("sigma11_MPa", "Composite $\\sigma_{11}$"), ("matrix_Q_MPa", "Matrix RMS Mises"))),
        ("combined", "Axial strain, oscillating shear and heat", "Stress (MPa)",
         (("sigma11_MPa", "Composite $\\sigma_{11}$"),
          ("sigmam12_MPa", r"Composite $\sqrt{2}\,\sigma_{12}$"))),
    )
    for ax, (file, title, ylabel, curves) in zip(axes.flat, cases):
        data = columns(directory / (file + ".csv"))
        for key, label in curves:
            ax.plot(data["time_s"], data[key], label=label, linewidth=1.7)
        ax.axhline(0, color="0.65", linewidth=0.6, zorder=0)
        ax.set(title=title, xlabel="Time (s)", ylabel=ylabel)
        ax.grid(alpha=0.2)
        ax.legend(frameon=False, loc="best", fontsize=8)
    fig.savefig(output, dpi=160)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    plot(args.results, args.output)
