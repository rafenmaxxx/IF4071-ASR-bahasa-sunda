"""Static figures for the report."""

from io import BytesIO

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
from matplotlib.ticker import FuncFormatter

from report_data import COLORS, EXPERIMENTS, LABELS, num


INK, MUTED, GRID = "#0b0b0b", "#52514e", "#e4e3df"
plt.rcParams["font.family"] = ["Times New Roman", "DejaVu Serif"]


def _axes(width, height, ylabel):
    figure, axes = plt.subplots(figsize=(width, height), dpi=220)
    axes.set_ylabel(ylabel, fontsize=9, color=MUTED)
    for side in ("top", "right", "left"):
        axes.spines[side].set_visible(False)
    axes.spines["bottom"].set_color(GRID)
    axes.tick_params(colors=MUTED, labelsize=9, length=0)
    axes.yaxis.grid(True, color=GRID, linewidth=0.6)
    axes.set_axisbelow(True)
    return figure, axes


def _legend(axes, columns):
    axes.legend(loc="lower left", bbox_to_anchor=(0, 1.02), ncol=columns, frameon=False,
                fontsize=9, labelcolor=MUTED, handlelength=1.2, borderaxespad=0)


def _finish(figure):
    buffer = BytesIO()
    figure.tight_layout()
    figure.savefig(buffer, format="png", facecolor="white")
    plt.close(figure)
    buffer.seek(0)
    return buffer


def _grouped_bars(axes, categories, values, label_size):
    width = 0.8 / len(EXPERIMENTS)
    for index, name in enumerate(EXPERIMENTS):
        positions = [x + (index - 1) * width for x in range(len(categories))]
        bars = axes.bar(positions, values[name], width=width, color=COLORS[name], label=LABELS[name],
                        edgecolor="white", linewidth=1.2)
        axes.bar_label(bars, labels=[num(v) for v in values[name]], fontsize=label_size, color=INK, padding=1)
    axes.set_xticks(range(len(categories)), categories)
    axes.margins(y=0.12)
    _legend(axes, len(EXPERIMENTS))


def flow_chart(steps, width=6.4, height=2.5):
    """Two rows of boxes read left to right, then right to left."""
    figure, axes = plt.subplots(figsize=(width, height), dpi=220)
    axes.set_xlim(0, 12.2)
    axes.set_ylim(0, 4.4)
    axes.axis("off")
    places = [(0.1, 2.6), (4.3, 2.6), (8.5, 2.6), (8.5, 0.2), (4.3, 0.2), (0.1, 0.2)]
    for index, ((title, _), (x, y)) in enumerate(zip(steps, places)):
        axes.add_patch(FancyBboxPatch((x, y), 3.5, 1.5, boxstyle="round,pad=0.02,rounding_size=0.18",
                                      facecolor="#f1f1f1", edgecolor=INK, linewidth=0.9))
        axes.text(x + 1.75, y + 0.75, f"{index + 1}. {title}", ha="center", va="center", fontsize=9.5, color=INK)
        if index + 1 < len(places):
            next_x, next_y = places[index + 1]
            if next_y == y:
                step = 1 if next_x > x else -1
                start = (x + 3.55, y + 0.75) if step > 0 else (x - 0.05, y + 0.75)
                end = (start[0] + step * 0.65, start[1])
            else:
                start, end = (x + 1.75, y - 0.05), (x + 1.75, next_y + 1.57)
            axes.annotate("", xy=end, xytext=start, arrowprops={"arrowstyle": "-|>", "color": INK, "lw": 1})
    return _finish(figure)


def metric_chart(project, width=6.0, height=2.9):
    figure, axes = _axes(width, height, "Tingkat kesalahan dalam persen")
    values = {name: [project.official[name][0] * 100, project.official[name][1] * 100] for name in EXPERIMENTS}
    _grouped_bars(axes, ["WER", "CER"], values, 9)
    return _finish(figure)


def speaker_chart(project, width=6.0, height=2.9):
    table = project.group_table("Speaker")
    figure, axes = _axes(width, height, "WER dalam persen")
    _grouped_bars(axes, list(table.group), {name: list(table[name] * 100) for name in EXPERIMENTS}, 8)
    return _finish(figure)


def loss_chart(project, width=6.0, height=2.7):
    figure, axes = _axes(width, height, "Loss validasi")
    last_epoch = 1
    for name in ("exp1", "exp2"):
        log = project.log["experiments"].get(name)
        if not log:
            continue
        epochs = [record["epoch"] for record in log["epochs"]]
        losses = [record["eval_loss"] for record in log["epochs"]]
        last_epoch = max(last_epoch, max(epochs))
        axes.plot(epochs, losses, color=COLORS[name], linewidth=2, marker="o", markersize=5, label=LABELS[name])
        best = losses[epochs.index(log["best_epoch"])]
        axes.plot([log["best_epoch"]], [best], color=COLORS[name], marker="o", markersize=10,
                  markeredgecolor="white", markeredgewidth=1.5)
        axes.annotate(num(losses[-1], 3), (epochs[-1], losses[-1]), textcoords="offset points",
                      xytext=(8, -3) if name == "exp2" else (4, 6), fontsize=9, color=INK)
        axes.annotate(num(best, 3), (log["best_epoch"], best), textcoords="offset points",
                      xytext=(0, -15), ha="center", fontsize=9, color=INK)
    axes.yaxis.set_major_formatter(FuncFormatter(lambda value, _: num(value, 2)))
    axes.set_xticks(range(1, last_epoch + 1))
    axes.set_xlim(0.8, last_epoch + 0.35)
    axes.margins(y=0.2)
    axes.set_xlabel("Epoch", fontsize=9, color=MUTED)
    _legend(axes, 2)
    return _finish(figure)
