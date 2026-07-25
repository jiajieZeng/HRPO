from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_PAYLOAD = (
    REPO_ROOT
    / "outputs"
    / "math_qwen25_7b_rollout_500q_8a_hidden_states_20260406_105031"
    / "hidden_state_action_composition_report_20260407"
    / "report_data"
    / "15_add_counterexamples_v2"
    / "classic_question_00405_pca3d.json"
)
DEFAULT_OUTPUT = (
    REPO_ROOT
    / "outputs"
    / "math_qwen25_7b_rollout_500q_8a_hidden_states_20260406_105031"
    / "hidden_state_action_composition_report_20260407"
    / "custom_plots"
    / "question_00405_three_traj_pca_2d.png"
)


TRAJECTORY_STYLE = {
    0: {"color": "#0B1F3A", "label": "A0 same path"},
    5: {"color": "#355C7D", "label": "A5 same path"},
    1: {"color": "#7A1F1F", "label": "A1 different path"},
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Plot a custom 2D PCA trajectory figure for three selected rollouts.")
    parser.add_argument("--payload", type=Path, default=DEFAULT_PAYLOAD)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--answer-indexes", type=int, nargs="+", default=[0, 5, 1])
    parser.add_argument("--turn-threshold-deg", type=float, default=24.0)
    return parser.parse_args()


def load_payload(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def turning_indices(coords_2d: np.ndarray, threshold_deg: float) -> list[int]:
    if coords_2d.shape[0] < 3:
        return []
    result: list[int] = []
    for idx in range(1, coords_2d.shape[0] - 1):
        v_prev = coords_2d[idx] - coords_2d[idx - 1]
        v_next = coords_2d[idx + 1] - coords_2d[idx]
        norm_prev = float(np.linalg.norm(v_prev))
        norm_next = float(np.linalg.norm(v_next))
        if norm_prev < 1e-8 or norm_next < 1e-8:
            continue
        cosine = float(np.dot(v_prev, v_next) / (norm_prev * norm_next))
        cosine = max(-1.0, min(1.0, cosine))
        angle_deg = math.degrees(math.acos(cosine))
        if angle_deg >= threshold_deg:
            result.append(idx)
    return result


def candidate_offsets() -> list[tuple[int, int]]:
    return [
        (26, 18),
        (26, -18),
        (-26, 18),
        (-26, -18),
        (36, 0),
        (-36, 0),
        (0, 28),
        (0, -28),
        (46, 16),
        (-46, 16),
        (46, -16),
        (-46, -16),
    ]


def add_non_overlapping_annotation(
    fig: plt.Figure,
    ax: plt.Axes,
    xy: np.ndarray,
    text: str,
    used_boxes: list,
    color: str,
    is_start: bool = False,
) -> None:
    renderer = fig.canvas.get_renderer()
    chosen = None
    bbox_style = dict(boxstyle="round,pad=0.22", facecolor="#fffdf9", edgecolor=color, linewidth=1.0, alpha=0.96)
    arrow_style = dict(arrowstyle="-", color=color, linewidth=1.1, alpha=0.9, shrinkA=0, shrinkB=5)

    for dx, dy in candidate_offsets():
        ann = ax.annotate(
            text,
            xy=(float(xy[0]), float(xy[1])),
            xytext=(dx, dy),
            textcoords="offset points",
            fontsize=14 if is_start else 13,
            fontweight="bold",
            color="#1c1c1c",
            ha="left" if dx >= 0 else "right",
            va="bottom" if dy >= 0 else "top",
            bbox=bbox_style,
            arrowprops=arrow_style,
            zorder=8,
        )
        fig.canvas.draw()
        bbox = ann.get_window_extent(renderer=fig.canvas.get_renderer()).expanded(1.08, 1.16)
        if all(not bbox.overlaps(prev) for prev in used_boxes):
            chosen = (ann, bbox)
            break
        ann.remove()

    if chosen is None:
        ann = ax.annotate(
            text,
            xy=(float(xy[0]), float(xy[1])),
            xytext=(34, 22),
            textcoords="offset points",
            fontsize=14 if is_start else 13,
            fontweight="bold",
            color="#1c1c1c",
            ha="left",
            va="bottom",
            bbox=bbox_style,
            arrowprops=arrow_style,
            zorder=8,
        )
        fig.canvas.draw()
        bbox = ann.get_window_extent(renderer=fig.canvas.get_renderer()).expanded(1.08, 1.16)
        chosen = (ann, bbox)

    used_boxes.append(chosen[1])


def main() -> None:
    args = parse_args()
    payload = load_payload(args.payload)
    answer_lookup = {int(item["answer_index"]): item for item in payload["answers"]}
    selected = [answer_lookup[idx] for idx in args.answer_indexes if idx in answer_lookup]
    if len(selected) != 3:
        raise ValueError(f"Expected 3 selected answers, got {len(selected)} from {args.answer_indexes}")

    plt.rcParams.update(
        {
            "font.size": 14,
            "axes.titlesize": 18,
            "axes.labelsize": 15,
            "xtick.labelsize": 12,
            "ytick.labelsize": 12,
            "legend.fontsize": 13,
        }
    )

    fig, ax = plt.subplots(figsize=(10.8, 7.8))
    used_boxes = []

    all_xy = []
    for item in selected:
        coords = np.asarray(item["coords"], dtype=np.float64)[:, :2]
        style = TRAJECTORY_STYLE[int(item["answer_index"])]
        color = style["color"]
        all_xy.append(coords)

        ax.plot(
            coords[:, 0],
            coords[:, 1],
            color=color,
            linewidth=3.2,
            alpha=0.98,
            solid_capstyle="round",
            label=style["label"],
            zorder=2,
        )
        ax.scatter(
            coords[:, 0],
            coords[:, 1],
            s=26,
            color=color,
            edgecolors="#f7f4ef",
            linewidths=0.8,
            zorder=3,
        )

        for turn_idx in turning_indices(coords, threshold_deg=args.turn_threshold_deg):
            ax.scatter(
                coords[turn_idx, 0],
                coords[turn_idx, 1],
                s=72,
                color=color,
                edgecolors="#ffffff",
                linewidths=1.2,
                zorder=5,
            )

        ax.scatter(
            coords[0, 0],
            coords[0, 1],
            s=92,
            color=color,
            edgecolors="#ffffff",
            linewidths=1.4,
            zorder=6,
        )
        ax.scatter(
            coords[-1, 0],
            coords[-1, 1],
            s=106,
            color=color,
            edgecolors="#ffffff",
            linewidths=1.5,
            zorder=7,
        )

    all_xy = np.vstack(all_xy)
    x_pad = (float(all_xy[:, 0].max()) - float(all_xy[:, 0].min())) * 0.08
    y_pad = (float(all_xy[:, 1].max()) - float(all_xy[:, 1].min())) * 0.10
    ax.set_xlim(float(all_xy[:, 0].min()) - x_pad, float(all_xy[:, 0].max()) + x_pad)
    ax.set_ylim(float(all_xy[:, 1].min()) - y_pad, float(all_xy[:, 1].max()) + y_pad)

    shared_start = np.asarray(selected[0]["coords"], dtype=np.float64)[0, :2]
    add_non_overlapping_annotation(
        fig=fig,
        ax=ax,
        xy=shared_start,
        text="Shared start",
        used_boxes=used_boxes,
        color="#303030",
        is_start=True,
    )

    for item in selected:
        coords = np.asarray(item["coords"], dtype=np.float64)[:, :2]
        style = TRAJECTORY_STYLE[int(item["answer_index"])]
        label = f"A{item['answer_index']} end"
        add_non_overlapping_annotation(
            fig=fig,
            ax=ax,
            xy=coords[-1],
            text=label,
            used_boxes=used_boxes,
            color=style["color"],
        )

    ratio = payload.get("explained_variance_ratio", [])
    ratio_text = ""
    if len(ratio) >= 2:
        ratio_text = f"  |  PC1 {ratio[0] * 100:.1f}%, PC2 {ratio[1] * 100:.1f}%"

    ax.set_title("Question 00405: two nearby same-path trajectories vs one different path" + ratio_text, pad=14)
    ax.set_xlabel("PCA 1")
    ax.set_ylabel("PCA 2")
    ax.grid(alpha=0.18, linewidth=0.8)
    ax.legend(loc="upper right", frameon=True, facecolor="#fffdf9", edgecolor="#d8d0c7")
    ax.set_facecolor("#fcfbf8")

    fig.tight_layout()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.output, dpi=240, bbox_inches="tight")
    plt.close(fig)
    print(args.output)


if __name__ == "__main__":
    main()
