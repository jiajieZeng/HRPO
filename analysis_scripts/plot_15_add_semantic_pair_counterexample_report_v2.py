from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401


SOFT_PAIR_TYPE_COLORS = {
    "same_family_same_route": "#7aa6a3",
    "same_family_diff_route": "#e2ac72",
    "diff_family": "#cf7f8f",
}

SOFT_ORDERING_COLORS = {
    "same_diff_gt_same_same_fraction_curve": "#e2ac72",
    "diff_family_gt_same_family_fraction_curve": "#cf7f8f",
    "diff_family_gt_same_diff_fraction_curve": "#7aa6a3",
}

SOFT_CLUSTER_COLORS = [
    "#7aa6a3",
    "#8ea3d1",
    "#d2a1c2",
    "#dfa96f",
    "#a1bf7f",
    "#d59282",
    "#90b4d0",
    "#b7a2d8",
]

SOFT_STATUS_COLORS = {
    "counterexample": "#cf7f8f",
    "ordered": "#7aa6a3",
}


def apply_soft_style() -> None:
    plt.rcParams.update(
        {
            "figure.facecolor": "#fffaf7",
            "axes.facecolor": "#fffdfb",
            "savefig.facecolor": "#fffaf7",
            "axes.edgecolor": "#d7cec7",
            "axes.labelcolor": "#564b46",
            "xtick.color": "#564b46",
            "ytick.color": "#564b46",
            "grid.color": "#ddd4cd",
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


def _make_bins(values: list[float]) -> int:
    return 18 if len(values) >= 18 else max(8, len(values) // 2)


def plot_gap_histograms_from_payload(payload: dict, out_path: Path) -> None:
    apply_soft_style()
    panels = payload["panels"]
    fig, axes = plt.subplots(1, len(panels), figsize=(12.5, 4.6))
    if len(panels) == 1:
        axes = [axes]
    for ax, panel in zip(axes, panels):
        values = np.asarray(panel["values"], dtype=np.float64)
        bins = int(panel.get("bins") or _make_bins(panel["values"]))
        ax.hist(
            values[values <= 0],
            bins=bins,
            color=SOFT_STATUS_COLORS["counterexample"],
            alpha=0.74,
            label="counterexample",
            edgecolor="#fffaf7",
            linewidth=0.8,
        )
        ax.hist(
            values[values > 0],
            bins=bins,
            color=SOFT_STATUS_COLORS["ordered"],
            alpha=0.72,
            label="ordered",
            edgecolor="#fffaf7",
            linewidth=0.8,
        )
        ax.axvline(0.0, color="#7d726c", linewidth=1.2, linestyle="--")
        ax.set_title(panel["title"])
        ax.set_xlabel(panel["x_label"])
        ax.set_ylabel(panel["y_label"])
        ax.grid(alpha=0.24)
        ax.legend(frameon=False)
    fig.suptitle(payload["title"], y=1.02)
    fig.tight_layout()
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def plot_cluster_gap_scatter_from_payload(payload: dict, out_path: Path) -> None:
    apply_soft_style()
    fig, axes = plt.subplots(1, 2, figsize=(12.7, 4.8))
    for ax, panel in zip(axes, payload["panels"]):
        x = np.asarray(panel["x"], dtype=np.float64)
        y = np.asarray(panel["y"], dtype=np.float64)
        status = panel["status"]
        colors = [SOFT_STATUS_COLORS["counterexample"] if item == "counterexample" else SOFT_STATUS_COLORS["ordered"] for item in status]
        ax.scatter(x, y, s=34, alpha=0.78, c=colors, edgecolors="#fffaf7", linewidths=0.45)
        ax.axvline(0.0, color="#7d726c", linewidth=1.2, linestyle="--")
        ax.set_xlabel(panel["x_label"])
        ax.set_ylabel(panel["y_label"])
        ax.set_title(panel["title"])
        ax.grid(alpha=0.24)
    fig.tight_layout()
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def plot_pair_type_curves_from_payload(payload: dict, out_path: Path) -> None:
    apply_soft_style()
    panels = payload["panels"]
    fig, axes = plt.subplots(1, len(panels), figsize=(14.2, 5.1), sharey=True)
    if len(panels) == 1:
        axes = [axes]
    progress_points = payload["progress_points"]
    for ax, panel in zip(axes, panels):
        for pair_type in ["same_family_same_route", "same_family_diff_route", "diff_family"]:
            curves = np.asarray(panel["curves_by_type"].get(pair_type, []), dtype=np.float64)
            if curves.size == 0:
                continue
            mean_curve = curves.mean(axis=0)
            std_curve = curves.std(axis=0)
            color = SOFT_PAIR_TYPE_COLORS[pair_type]
            ax.plot(progress_points, mean_curve, linewidth=2.5, color=color, label=panel["labels"][pair_type])
            ax.fill_between(progress_points, mean_curve - std_curve, mean_curve + std_curve, color=color, alpha=0.16)
        ax.set_title(panel["title"], fontsize=10.2, pad=12)
        ax.set_xlabel(panel["x_label"])
        ax.grid(alpha=0.24)
        ax.legend(frameon=False)
    axes[0].set_ylabel(payload["y_label"])
    fig.tight_layout(pad=1.2, w_pad=2.0)
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def plot_ordering_fraction_from_payload(payload: dict, out_path: Path) -> None:
    apply_soft_style()
    fig, ax = plt.subplots(figsize=(7.9, 4.8))
    progress_points = payload["progress_points"]
    for key, label in payload["labels"].items():
        values = payload["curves"].get(key, [])
        if not values:
            continue
        ax.plot(progress_points, values, linewidth=2.5, color=SOFT_ORDERING_COLORS[key], label=label)
    ax.set_ylim(0.0, 1.0)
    ax.set_xlabel(payload["x_label"])
    ax.set_ylabel(payload["y_label"])
    ax.set_title(payload["title"])
    ax.grid(alpha=0.24)
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def plot_single_question_curve_from_payload(payload: dict, out_path: Path) -> None:
    apply_soft_style()
    fig, ax = plt.subplots(figsize=(7.3, 4.7))
    progress_points = payload["progress_points"]
    for pair_type in ["same_family_same_route", "same_family_diff_route", "diff_family"]:
        values = payload["curves"].get(pair_type)
        if values is None:
            continue
        label = f"{payload['labels'][pair_type]} (pair={payload['pair_counts'].get(pair_type, 0)})"
        ax.plot(progress_points, values, linewidth=2.5, color=SOFT_PAIR_TYPE_COLORS[pair_type], label=label)
    ax.set_xlabel(payload["x_label"])
    ax.set_ylabel(payload["y_label"])
    ax.set_title(payload["title"])
    ax.grid(alpha=0.24)
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def _answer_color(answer: dict, idx: int) -> str:
    cluster_label = str(answer.get("cluster_label", ""))
    if cluster_label:
        cluster_offset = max(0, ord(cluster_label[0]) - ord("A"))
        return SOFT_CLUSTER_COLORS[cluster_offset % len(SOFT_CLUSTER_COLORS)]
    return SOFT_CLUSTER_COLORS[idx % len(SOFT_CLUSTER_COLORS)]


def plot_3d_pca_from_payload(payload: dict, out_path: Path) -> None:
    apply_soft_style()
    fig = plt.figure(figsize=(8.2, 6.6))
    ax = fig.add_subplot(111, projection="3d")

    for idx, answer in enumerate(payload["answers"]):
        coords = np.asarray(answer["coords"], dtype=np.float64)
        if coords.size == 0:
            continue
        color = _answer_color(answer, idx)
        ax.plot(coords[:, 0], coords[:, 1], coords[:, 2], color=color, linewidth=2.15, alpha=0.92)
        ax.scatter(coords[0, 0], coords[0, 1], coords[0, 2], s=32, color=color, marker="o", edgecolors="#4d423e", linewidths=0.45)
        ax.scatter(coords[-1, 0], coords[-1, 1], coords[-1, 2], s=44, color=color, marker="X", edgecolors="#4d423e", linewidths=0.45)
        ax.text(coords[-1, 0], coords[-1, 1], coords[-1, 2], f"A{answer['answer_index']}", fontsize=8.5, color="#4d423e")

    ratio = payload.get("explained_variance_ratio", [])
    ratio_text = ", ".join(f"PC{i + 1}={value * 100:.1f}%" for i, value in enumerate(ratio[:3])) if ratio else "ratio unavailable"
    ax.set_title(f"{payload['title']}\n{ratio_text}")
    ax.set_xlabel("PCA 1")
    ax.set_ylabel("PCA 2")
    ax.set_zlabel("PCA 3")
    ax.view_init(elev=23, azim=-58)

    pane_color = (1.0, 0.988, 0.975, 1.0)
    for axis in [ax.xaxis, ax.yaxis, ax.zaxis]:
        axis.pane.set_facecolor(pane_color)
        axis.pane.set_edgecolor("#ddd4cd")
    ax.grid(True, alpha=0.18)

    fig.tight_layout()
    fig.savefig(out_path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def regenerate_from_export_dir(export_dir: Path, plots_dir: Path | None = None) -> list[Path]:
    export_dir = export_dir.resolve()
    plots_dir = (plots_dir or export_dir.parent / "plots_15_add_counterexamples_v2").resolve()
    plots_dir.mkdir(parents=True, exist_ok=True)

    manifest = read_json(export_dir / "plot_manifest.json")
    produced = []
    for item in manifest["plots"]:
        data_path = export_dir / item["data_file"]
        out_path = plots_dir / item["output_file"]
        payload = read_json(data_path)
        kind = item["kind"]
        if kind == "gap_histograms":
            plot_gap_histograms_from_payload(payload, out_path)
        elif kind == "cluster_gap_scatter":
            plot_cluster_gap_scatter_from_payload(payload, out_path)
        elif kind == "pair_type_curves":
            plot_pair_type_curves_from_payload(payload, out_path)
        elif kind == "ordering_fraction":
            plot_ordering_fraction_from_payload(payload, out_path)
        elif kind == "single_question_curve":
            plot_single_question_curve_from_payload(payload, out_path)
        elif kind == "pca_3d":
            plot_3d_pca_from_payload(payload, out_path)
        else:
            raise ValueError(f"Unsupported plot kind: {kind}")
        produced.append(out_path)
    return produced


def main() -> None:
    parser = argparse.ArgumentParser(description="Regenerate 15_add counterexample report plots from exported JSON payloads.")
    parser.add_argument("--export-dir", type=Path, required=True)
    parser.add_argument("--plots-dir", type=Path, default=None)
    args = parser.parse_args()

    produced = regenerate_from_export_dir(args.export_dir, args.plots_dir)
    for path in produced:
        print(path)


if __name__ == "__main__":
    main()
