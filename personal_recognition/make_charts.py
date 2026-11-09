"""Presentation charts from results/orbit_eval.json."""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).parent
RESULTS = HERE / "results"
SURFACE, INK, INK_2, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e2dd"
MODELS = [  # fixed color per model on every chart
    ("mobileclip2-s0", "MobileCLIP2-S0 (11M)", "#2a78d6"),
    ("dinov2-small", "DINOv2-small (22M)", "#eb6834"),
    ("dinov2-base", "DINOv2-base (87M)", "#1baf7a"),
    ("siglip-base", "SigLIP-base (93M)", "#eda100"),
]

plt.rcParams.update({
    "font.family": "Helvetica Neue", "font.size": 11, "text.color": INK, "axes.labelcolor": INK_2,
    "xtick.color": INK_2, "ytick.color": INK_2, "axes.edgecolor": GRID, "figure.facecolor": SURFACE,
    "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
})


def style(ax, xgrid=True):
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.tick_params(length=0)
    if xgrid:
        ax.grid(axis="x", color=GRID, linewidth=0.8)
    else:
        ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def title(fig, text, sub):
    fig.text(0.02, 0.965, text, fontsize=14, fontweight="bold", va="top")
    fig.text(0.02, 0.905, sub, fontsize=10.5, color=INK_2, va="top")


def chart_steps(r):
    m = r["models"]["mobileclip2-s0"]
    a = m["task_a"]
    steps = [
        ("1 photo, whole frame (how we tested before)", a["1 photo, whole frame, single frame"]),
        ("+ 10 enrollment photos", a["10 photos, whole frame, single frame"]),
        ("+ crop to the detector's box", a["10 photos, object crops, single frame"]),
        ("+ use 0.5 s of video, not 1 frame", a["10 photos, object crops, 0.5 s of video"]),
        ("+ store whole and cropped views", a["10 photos stored whole + cropped, 0.5 s of video"]),
    ]
    fig, ax = plt.subplots(figsize=(9, 4.4))
    fig.subplots_adjust(left=0.36, right=0.93, top=0.78, bottom=0.12)
    labels = [s for s, _ in steps][::-1]
    values = [v * 100 for _, v in steps][::-1]
    ax.barh(labels, values, color=MODELS[0][2], height=0.55)
    for y, v in enumerate(values):
        ax.text(v + 1, y, f"{v:.0f}%", va="center", fontsize=11, color=INK)
    chance = r["dataset"]["chance_task_a"] * 100
    ax.axvline(chance, color=INK_2, linewidth=1, linestyle=(0, (3, 3)))
    ax.text(chance + 1, len(values) - 0.45, f"random guess {chance:.0f}%", fontsize=9, color=INK_2)
    ax.set_xlim(0, 100)
    ax.set_xlabel("accuracy, % of video clips")
    style(ax)
    title(fig, "\"Which of my things is this?\" - MobileCLIP2-S0 on ORBIT",
          f"{r['dataset']['objects']} personal objects from {r['dataset']['people']} blind/low-vision people, "
          "filmed in their own homes")
    fig.savefig(RESULTS / "chart_accuracy_steps.png", dpi=200)


def chart_corrections(r):
    fig, ax = plt.subplots(figsize=(9, 4.4))
    fig.subplots_adjust(left=0.09, right=0.97, top=0.78, bottom=0.14)
    xs = [0, 1, 2]
    legend_labels = []
    for key, label, color in MODELS:
        c = r["models"][key]["task_b_corrections"]
        ys = [c[str(n)]["balanced_accuracy"] * 100 for n in xs]
        ax.plot(xs, ys, color=color, linewidth=2, marker="o", markersize=8,
                markeredgecolor=SURFACE, markeredgewidth=2)
        legend_labels.append(f"{label}: {ys[0]:.0f}% -> {ys[-1]:.0f}%")
    ax.axhline(50, color=INK_2, linewidth=1, linestyle=(0, (3, 3)))
    ax.text(0.02, 51, "coin flip", fontsize=9, color=INK_2)
    ax.set_xticks(xs, ["no corrections", "said \"not mine\" once", "twice"])
    ax.set_xlim(-0.15, 2.15)
    ax.set_ylim(45, 100)
    ax.set_ylabel("balanced accuracy, %")
    ax.legend([plt.Line2D([], [], color=c, linewidth=2) for _, _, c in MODELS], legend_labels,
              loc="upper left", frameon=False, fontsize=9.5, ncol=2)
    style(ax, xgrid=False)
    title(fig, "\"Is this mine or someone else's?\" - same kind of item, different owner",
          "Keys, wallets, phones, sunglasses, watches... owned by different ORBIT participants")
    fig.savefig(RESULTS / "chart_lookalike_corrections.png", dpi=200)


def chart_failures(r):
    conditions = list(r["models"]["mobileclip2-s0"]["task_c"])
    fig, ax = plt.subplots(figsize=(9, 5.2))
    fig.subplots_adjust(left=0.2, right=0.97, top=0.82, bottom=0.1)
    h = 0.18
    for k, (key, label, color) in enumerate(MODELS):
        vals = [r["models"][key]["task_c"][c] * 100 for c in conditions]
        ys = [i + (k - 1.5) * h for i in range(len(conditions))]
        ax.barh(ys, vals, height=h * 0.85, color=color, label=label)
    ax.set_yticks(range(len(conditions)), ["clear view" if c == "none" else c for c in conditions])
    ax.invert_yaxis()
    ax.set_xlim(0, 100)
    ax.set_xlabel("accuracy, % of frames (\"which of my things\", single frame)")
    ax.legend(loc="lower left", bbox_to_anchor=(-0.22, 1.0), ncol=4, frameon=False, fontsize=9)
    style(ax)
    fig.text(0.02, 0.975, "What breaks recognition: simulated phone-camera problems", fontsize=14,
             fontweight="bold", va="top")
    fig.savefig(RESULTS / "chart_failure_modes.png", dpi=200)


if __name__ == "__main__":
    results = json.loads((RESULTS / "orbit_eval.json").read_text())
    chart_steps(results)
    chart_corrections(results)
    chart_failures(results)
    print("Saved charts to", RESULTS)
