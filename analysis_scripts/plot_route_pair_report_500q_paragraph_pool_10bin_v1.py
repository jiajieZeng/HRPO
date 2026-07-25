from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401


def apply_soft_style() -> None:
    plt.rcParams.update(
        {
            "figure.facecolor": "#ffffff",
            "axes.facecolor": "#ffffff",
            "savefig.facecolor": "#ffffff",
            "axes.edgecolor": "#d9d9d9",
            "axes.labelcolor": "#564b46",
            "xtick.color": "#564b46",
            "ytick.color": "#564b46",
            "grid.color": "#dddddd",
            "grid.alpha": 0.30,
            "axes.grid": False,
            "font.size": 10.5,
            "axes.titleweight": "semibold",
            "axes.titlesize": 12.0,
            "axes.labelsize": 10.5,
            "legend.fontsize": 9.5,
        }
    )


def read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def save_figure(fig, out_path: Path, dpi: int) -> None:
    fig.savefig(out_path, dpi=dpi, bbox_inches="tight")
    fig.savefig(out_path.with_suffix(".pdf"), bbox_inches="tight")
    fig.savefig(out_path.with_suffix(".svg"), bbox_inches="tight")


def _plot_curve_panel(ax, panel: dict) -> None:
    x = np.asarray(panel["x"], dtype=np.float64)
    for series in panel["series"]:
        y = np.asarray(series["y"], dtype=np.float64)
        color = series["color"]
        ax.plot(x, y, linewidth=float(series.get("linewidth", 2.4)), color=color, label=series["label"])
        band = series.get("band")
        if band:
            lower = np.asarray(band["lower"], dtype=np.float64)
            upper = np.asarray(band["upper"], dtype=np.float64)
            ax.fill_between(x, lower, upper, color=color, alpha=float(band.get("alpha", 0.16)))
    if panel.get("hline_zero"):
        ax.axhline(0.0, color="#7d726c", linewidth=1.1, linestyle="--")
    if panel.get("ylim") is not None:
        ax.set_ylim(*panel["ylim"])
    ax.set_title(panel["title"])
    ax.set_xlabel(panel["x_label"])
    ax.set_ylabel(panel["y_label"])
    ax.grid(alpha=0.24)
    if panel.get("legend", True):
        ax.legend(frameon=False)


def plot_curve(payload: dict, out_path: Path) -> None:
    apply_soft_style()
    fig, ax = plt.subplots(figsize=tuple(payload.get("figsize", [7.8, 4.8])))
    _plot_curve_panel(ax, payload["panel"])
    fig.tight_layout()
    save_figure(fig, out_path, dpi=int(payload.get("dpi", 200)))
    plt.close(fig)


def plot_curve_panels(payload: dict, out_path: Path) -> None:
    apply_soft_style()
    panels = payload["panels"]
    fig, axes = plt.subplots(
        1,
        len(panels),
        figsize=tuple(payload.get("figsize", [13.0, 4.8])),
        sharey=bool(payload.get("sharey", False)),
    )
    if len(panels) == 1:
        axes = [axes]
    for ax, panel in zip(axes, panels):
        _plot_curve_panel(ax, panel)
    fig.tight_layout()
    save_figure(fig, out_path, dpi=int(payload.get("dpi", 200)))
    plt.close(fig)


def plot_histogram(payload: dict, out_path: Path) -> None:
    apply_soft_style()
    fig, ax = plt.subplots(figsize=tuple(payload.get("figsize", [7.2, 4.8])))
    values = np.asarray(payload["values"], dtype=np.float64)
    bins = payload["bins"]
    ax.hist(values, bins=bins, color=payload["color"], alpha=float(payload.get("alpha", 0.84)), edgecolor="#ffffff", linewidth=0.9)
    if payload.get("hline_zero"):
        ax.axhline(0.0, color="#7d726c", linewidth=1.1, linestyle="--")
    if payload.get("vline_zero"):
        ax.axvline(0.0, color="#7d726c", linewidth=1.1, linestyle="--")
    ax.set_title(payload["title"])
    ax.set_xlabel(payload["x_label"])
    ax.set_ylabel(payload["y_label"])
    ax.grid(axis="y", alpha=0.24)
    fig.tight_layout()
    save_figure(fig, out_path, dpi=int(payload.get("dpi", 200)))
    plt.close(fig)


def plot_bar_group(payload: dict, out_path: Path) -> None:
    apply_soft_style()
    groups = payload["groups"]
    series = payload["series"]
    width = float(payload.get("width", 0.24))
    x = np.arange(len(groups), dtype=np.float64)
    offsets = np.linspace(-(len(series) - 1) * width / 2.0, (len(series) - 1) * width / 2.0, len(series))

    fig, ax = plt.subplots(figsize=tuple(payload.get("figsize", [9.0, 4.8])))
    annotate = payload.get("annotate")
    for offset, item in zip(offsets, series):
        values = np.asarray(item["values"], dtype=np.float64)
        bars = ax.bar(x + offset, values, width=width, color=item["color"], label=item["label"])
        if annotate == "percent":
            for bar, value in zip(bars, values):
                ax.text(bar.get_x() + bar.get_width() / 2.0, min(0.98, value + 0.025), f"{value * 100:.1f}%", ha="center", va="bottom", fontsize=9)
        elif annotate == "float":
            for bar, value in zip(bars, values):
                ax.text(bar.get_x() + bar.get_width() / 2.0, value + 0.01, f"{value:.3f}", ha="center", va="bottom", fontsize=9)

    ax.set_xticks(x)
    ax.set_xticklabels(groups)
    if payload.get("ylim") is not None:
        ax.set_ylim(*payload["ylim"])
    ax.set_title(payload["title"])
    ax.set_xlabel(payload.get("x_label", ""))
    ax.set_ylabel(payload["y_label"])
    ax.grid(axis="y", alpha=0.24)
    ax.legend(frameon=False)
    fig.tight_layout()
    save_figure(fig, out_path, dpi=int(payload.get("dpi", 200)))
    plt.close(fig)


def _answer_color(answer: dict, default_idx: int) -> str:
    color = answer.get("color")
    if color:
        return str(color)
    palette = ["#7aa6a3", "#8ea3d1", "#d2a1c2", "#dfa96f", "#a1bf7f", "#d59282", "#90b4d0", "#b7a2d8"]
    return palette[default_idx % len(palette)]


def plot_pca_3d(payload: dict, out_path: Path) -> None:
    apply_soft_style()
    fig = plt.figure(figsize=tuple(payload.get("figsize", [8.2, 6.6])))
    ax = fig.add_subplot(111, projection="3d")

    for idx, answer in enumerate(payload["answers"]):
        coords = np.asarray(answer["coords"], dtype=np.float64)
        if coords.size == 0:
            continue
        color = _answer_color(answer, idx)
        ax.plot(coords[:, 0], coords[:, 1], coords[:, 2], color=color, linewidth=2.15, alpha=0.92)
        ax.scatter(coords[0, 0], coords[0, 1], coords[0, 2], s=32, color=color, marker="o", edgecolors="#4d423e", linewidths=0.45)
        ax.scatter(coords[-1, 0], coords[-1, 1], coords[-1, 2], s=44, color=color, marker="X", edgecolors="#4d423e", linewidths=0.45)
        ax.text(coords[-1, 0], coords[-1, 1], coords[-1, 2], f"A{answer['answer_index']}", fontsize=8.4, color="#4d423e")

    ax.set_title(payload["title"])
    ax.set_xlabel("PCA 1")
    ax.set_ylabel("PCA 2")
    ax.set_zlabel("PCA 3")
    view = payload.get("view", {"elev": 23, "azim": -58})
    ax.view_init(elev=float(view.get("elev", 23)), azim=float(view.get("azim", -58)))

    pane_color = (1.0, 1.0, 1.0, 1.0)
    for axis in [ax.xaxis, ax.yaxis, ax.zaxis]:
        axis.pane.set_facecolor(pane_color)
        axis.pane.set_edgecolor("#ddd4cd")
    ax.grid(True, alpha=0.18)

    fig.tight_layout()
    save_figure(fig, out_path, dpi=int(payload.get("dpi", 220)))
    plt.close(fig)


def regenerate_from_export_dir(export_dir: Path, plots_dir: Path | None = None) -> list[Path]:
    export_dir = export_dir.resolve()
    plots_dir = (plots_dir or export_dir.parent.parent / "plots_route_pair_10bin_v1").resolve()
    plots_dir.mkdir(parents=True, exist_ok=True)

    manifest = read_json(export_dir / "plot_manifest.json")
    produced = []
    for item in manifest["plots"]:
        data_path = export_dir / item["data_file"]
        out_path = plots_dir / item["output_file"]
        payload = read_json(data_path)
        kind = item["kind"]
        if kind == "curve":
            plot_curve(payload, out_path)
        elif kind == "curve_panels":
            plot_curve_panels(payload, out_path)
        elif kind == "histogram":
            plot_histogram(payload, out_path)
        elif kind == "bar_group":
            plot_bar_group(payload, out_path)
        elif kind == "pca_3d":
            plot_pca_3d(payload, out_path)
        else:
            raise ValueError(f"Unsupported plot kind: {kind}")
        produced.append(out_path)
    return produced


def main() -> None:
    parser = argparse.ArgumentParser(description="Regenerate path-pair paragraph-pool 10bin v1 plots from exported JSON payloads.")
    parser.add_argument("--export-dir", type=Path, required=True)
    parser.add_argument("--plots-dir", type=Path, default=None)
    args = parser.parse_args()

    produced = regenerate_from_export_dir(args.export_dir, args.plots_dir)
    for path in produced:
        print(path)


if __name__ == "__main__":
    main()
