"""Static charts for the report and presentation."""

from io import BytesIO

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from report_data import COLORS, EXPERIMENTS, LABELS


INK, MUTED, GRID = "#0b0b0b", "#52514e", "#e4e3df"


def _axes(width, height, title, ylabel):
    figure, axes = plt.subplots(figsize=(width, height), dpi=220)
    axes.set_title(title, loc="left", fontsize=10, color=INK, pad=24)
    axes.set_ylabel(ylabel, fontsize=8, color=MUTED)
    for side in ("top", "right", "left"):
        axes.spines[side].set_visible(False)
    axes.spines["bottom"].set_color(GRID)
    axes.tick_params(colors=MUTED, labelsize=8, length=0)
    axes.yaxis.grid(True, color=GRID, linewidth=0.6)
    axes.set_axisbelow(True)
    return figure, axes


def _legend(axes, columns):
    axes.legend(loc="lower left", bbox_to_anchor=(0, 1.0), ncol=columns, frameon=False,
                fontsize=8, labelcolor=MUTED, handlelength=1.2, borderaxespad=0)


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
        axes.bar_label(bars, labels=[f"{v:.1f}" for v in values[name]], fontsize=label_size, color=INK, padding=1)
    axes.set_xticks(range(len(categories)), categories)
    axes.margins(y=0.12)
    _legend(axes, len(EXPERIMENTS))


def metric_chart(project, width=6.4, height=2.9):
    figure, axes = _axes(width, height, "WER dan CER pada test set (lebih rendah lebih baik)", "Error rate (%)")
    values = {name: [project.official[name][0] * 100, project.official[name][1] * 100] for name in EXPERIMENTS}
    _grouped_bars(axes, ["WER", "CER"], values, 8)
    return _finish(figure)


def speaker_chart(project, width=6.4, height=2.9):
    table = project.group_table("Speaker")
    figure, axes = _axes(width, height, "WER per penutur uji", "WER (%)")
    _grouped_bars(axes, list(table.group), {name: list(table[name] * 100) for name in EXPERIMENTS}, 7)
    return _finish(figure)


def loss_chart(project, width=6.4, height=2.7):
    figure, axes = _axes(width, height, "Loss validasi per epoch (titik besar: checkpoint terpilih)", "Loss validasi")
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
        axes.annotate(f"{losses[-1]:.3f}", (epochs[-1], losses[-1]), textcoords="offset points",
                      xytext=(8, -3) if name == "exp2" else (4, 6), fontsize=8, color=INK)
        axes.annotate(f"{best:.3f}", (log["best_epoch"], best), textcoords="offset points",
                      xytext=(0, -14), ha="center", fontsize=8, color=INK)
    axes.set_xticks(range(1, last_epoch + 1))
    axes.set_xlim(0.8, last_epoch + 0.35)
    axes.margins(y=0.2)
    axes.set_xlabel("Epoch", fontsize=8, color=MUTED)
    _legend(axes, 2)
    return _finish(figure)
