from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from mpl_toolkits.mplot3d import proj3d


REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_PAYLOAD = (
    REPO_ROOT
    / "outputs"
    / "math_qwen25_7b_rollout_500q_8a_hidden_states_20260406_105031"
    / "hidden_state_action_composition_report_20260407"
    / "report_data"
    / "15_add_counterexamples_v2"
    / "classic_question_00387_pca3d.json"
)
DEFAULT_OUTPUT = (
    REPO_ROOT
    / "outputs"
    / "math_qwen25_7b_rollout_500q_8a_hidden_states_20260406_105031"
    / "hidden_state_action_composition_report_20260407"
    / "custom_plots"
    / "question_00387_three_traj_pca_3d.png"
)


TRAJECTORY_COLORS = ["#d78a93", "#7f98c6", "#e6b782"]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Plot a custom 3D PCA trajectory figure for three selected rollouts.")
    parser.add_argument("--payload", type=Path, default=DEFAULT_PAYLOAD)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--answer-indexes", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--turn-threshold-deg", type=float, default=24.0)
    parser.add_argument("--elev", type=float, default=None)
    parser.add_argument("--azim", type=float, default=None)
    parser.add_argument("--title", type=str, default="")
    parser.add_argument("--show-legend", action="store_true")
    return parser.parse_args()


def load_payload(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def turning_indices(coords_3d: np.ndarray, threshold_deg: float) -> list[int]:
    if coords_3d.shape[0] < 3:
        return []
    result: list[int] = []
    for idx in range(1, coords_3d.shape[0] - 1):
        v_prev = coords_3d[idx] - coords_3d[idx - 1]
        v_next = coords_3d[idx + 1] - coords_3d[idx]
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


def _candidate_offsets() -> list[tuple[int, int]]:
    return [
        (88, 44),
        (88, -44),
        (-88, 44),
        (-88, -44),
        (112, 20),
        (-112, 20),
        (112, -20),
        (-112, -20),
        (72, 76),
        (-72, 76),
        (72, -76),
        (-72, -76),
        (0, 96),
        (0, -96),
    ]


def projected_separation_score(ax, same_left: np.ndarray, same_right: np.ndarray, diff_path: np.ndarray) -> tuple[float, float, float]:
    proj = ax.get_proj()

    def project(arr: np.ndarray) -> np.ndarray:
        pts = []
        for x, y, z in arr:
            x2, y2, _ = proj3d.proj_transform(float(x), float(y), float(z), proj)
            pts.append((x2, y2))
        return np.asarray(pts, dtype=np.float64)

    left_2d = project(same_left)
    right_2d = project(same_right)
    diff_2d = project(diff_path)
    same_gap = float(np.mean(np.linalg.norm(left_2d - right_2d, axis=1)))
    diff_gap = float(
        (
            np.mean(np.linalg.norm(left_2d - diff_2d, axis=1))
            + np.mean(np.linalg.norm(right_2d - diff_2d, axis=1))
        )
        / 2.0
    )
    return diff_gap / (same_gap + 1e-6), same_gap, diff_gap


def interpolate_path(coords: np.ndarray, target_len: int = 40) -> np.ndarray:
    coords = np.asarray(coords, dtype=np.float64)
    if coords.shape[0] == target_len:
        return coords
    seg_lens = np.linalg.norm(np.diff(coords, axis=0), axis=1)
    t = np.concatenate([[0.0], np.cumsum(seg_lens)])
    if float(t[-1]) <= 1e-8:
        return np.repeat(coords[:1], target_len, axis=0)
    grid = np.linspace(0.0, float(t[-1]), target_len)
    dims = [np.interp(grid, t, coords[:, dim]) for dim in range(coords.shape[1])]
    return np.stack(dims, axis=1)


def choose_best_view(same_left: np.ndarray, same_right: np.ndarray, diff_path: np.ndarray) -> tuple[float, float]:
    best: tuple[float, float, float] | None = None
    fig = plt.figure(figsize=(4, 4))
    ax = fig.add_subplot(111, projection="3d")
    try:
        for elev in range(12, 55, 2):
            for azim in range(-120, -18, 2):
                ax.view_init(elev=elev, azim=azim)
                score, _same_gap, _diff_gap = projected_separation_score(ax, same_left, same_right, diff_path)
                if best is None or score > best[0]:
                    best = (score, float(elev), float(azim))
    finally:
        plt.close(fig)
    assert best is not None
    return best[1], best[2]


def annotate_projected_point(
    fig: plt.Figure,
    ax,
    xyz: np.ndarray,
    text: str,
    color: str,
    used_boxes: list,
    blocked_points: np.ndarray,
    fontsize: float,
) -> None:
    x2, y2, _ = proj3d.proj_transform(float(xyz[0]), float(xyz[1]), float(xyz[2]), ax.get_proj())
    xy_disp = ax.transData.transform((x2, y2))
    xy_axes = ax.transAxes.inverted().transform(xy_disp)
    renderer = fig.canvas.get_renderer()
    bbox_style = dict(boxstyle="round,pad=0.22", facecolor="#fffdf9", edgecolor=color, linewidth=1.0, alpha=0.97)
    arrow_style = dict(arrowstyle="-", color=color, linewidth=1.2, alpha=0.95, shrinkA=2, shrinkB=4)

    chosen = None
    for dx, dy in _candidate_offsets():
        ann = ax.annotate(
            text,
            xy=xy_axes,
            xycoords=ax.transAxes,
            xytext=(dx, dy),
            textcoords="offset points",
            ha="left" if dx >= 0 else "right",
            va="bottom" if dy >= 0 else "top",
            fontsize=fontsize,
            fontweight="bold",
            color="#1f1f1f",
            bbox=bbox_style,
            arrowprops=arrow_style,
            zorder=20,
        )
        fig.canvas.draw()
        bbox = ann.get_window_extent(renderer=fig.canvas.get_renderer()).expanded(1.08, 1.15)
        if all(not bbox.overlaps(prev) for prev in used_boxes) and not _bbox_hits_points(bbox, blocked_points):
            chosen = (ann, bbox)
            break
        ann.remove()

    if chosen is None:
        ann = ax.annotate(
            text,
            xy=xy_axes,
            xycoords=ax.transAxes,
            xytext=(32, 22),
            textcoords="offset points",
            ha="left",
            va="bottom",
            fontsize=fontsize,
            fontweight="bold",
            color="#1f1f1f",
            bbox=bbox_style,
            arrowprops=arrow_style,
            zorder=20,
        )
        fig.canvas.draw()
        bbox = ann.get_window_extent(renderer=fig.canvas.get_renderer()).expanded(1.08, 1.15)
        chosen = (ann, bbox)

    used_boxes.append(chosen[1])


def _bbox_hits_points(bbox, points: np.ndarray, pad_px: float = 16.0) -> bool:
    if points.size == 0:
        return False
    x0 = bbox.x0 - pad_px
    x1 = bbox.x1 + pad_px
    y0 = bbox.y0 - pad_px
    y1 = bbox.y1 + pad_px
    inside_x = (points[:, 0] >= x0) & (points[:, 0] <= x1)
    inside_y = (points[:, 1] >= y0) & (points[:, 1] <= y1)
    return bool(np.any(inside_x & inside_y))


def collect_projected_display_points(fig: plt.Figure, ax, coords_list: list[np.ndarray]) -> np.ndarray:
    points: list[tuple[float, float]] = []
    proj = ax.get_proj()
    for coords in coords_list:
        for x, y, z in coords:
            x2, y2, _ = proj3d.proj_transform(float(x), float(y), float(z), proj)
            disp_xy = ax.transData.transform((x2, y2))
            points.append((float(disp_xy[0]), float(disp_xy[1])))
    if not points:
        return np.zeros((0, 2), dtype=np.float64)
    return np.asarray(points, dtype=np.float64)


def add_direction_arrows(ax, coords: np.ndarray, color: str) -> None:
    if coords.shape[0] < 2:
        return
    deltas = coords[1:] - coords[:-1]
    seg_norms = np.linalg.norm(deltas, axis=1)
    valid = [idx for idx, value in enumerate(seg_norms) if value > 1e-8]
    if not valid:
        return
    arrow_count = min(3, len(valid))
    pick_positions = np.linspace(0, len(valid) - 1, arrow_count).round().astype(int)
    selected = sorted({valid[int(pos)] for pos in pick_positions})
    starts = []
    short_deltas = []
    for idx in selected:
        delta = deltas[idx]
        mid = 0.5 * (coords[idx] + coords[idx + 1])
        start = mid - 0.18 * delta
        starts.append(start)
        short_deltas.append(0.36 * delta)
    starts_arr = np.asarray(starts, dtype=np.float64)
    deltas_arr = np.asarray(short_deltas, dtype=np.float64)
    ax.quiver(
        starts_arr[:, 0],
        starts_arr[:, 1],
        starts_arr[:, 2],
        deltas_arr[:, 0],
        deltas_arr[:, 1],
        deltas_arr[:, 2],
        color=color,
        linewidth=1.45,
        arrow_length_ratio=0.28,
        alpha=0.92,
        normalize=False,
        pivot="tail",
    )


def draw_corner_legend(ax, styles_in_order: list[dict[str, str]]) -> None:
    x0 = 0.035
    y0 = 0.965
    step = 0.065
    ax.text2D(
        x0,
        y0,
        "Trajectories",
        transform=ax.transAxes,
        ha="left",
        va="top",
        fontsize=14,
        fontweight="bold",
        color="#1f1f1f",
        bbox=dict(boxstyle="round,pad=0.28", facecolor="#fffdf9", edgecolor="#d9d2c8", alpha=0.96),
        zorder=40,
    )
    for idx, style in enumerate(styles_in_order):
        ax.text2D(
            x0 + 0.012,
            y0 - 0.07 - idx * step,
            f"{style['label']}",
            transform=ax.transAxes,
            ha="left",
            va="top",
            fontsize=15,
            fontweight="bold",
            color=style["color"],
            zorder=41,
        )


def main() -> None:
    args = parse_args()
    payload = load_payload(args.payload)
    answer_lookup = {int(item["answer_index"]): item for item in payload["answers"]}
    selected = [answer_lookup[idx] for idx in args.answer_indexes if idx in answer_lookup]
    if len(selected) != 3:
        raise ValueError(f"Expected 3 selected answers, got {len(selected)} from {args.answer_indexes}")
    styles = {
        int(item["answer_index"]): {"color": TRAJECTORY_COLORS[pos], "label": f"A{pos}"}
        for pos, item in enumerate(selected)
    }
    styles_in_order = [styles[int(item["answer_index"])] for item in selected]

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

    fig = plt.figure(figsize=(10.6, 8.2))
    ax = fig.add_subplot(111, projection="3d")
    if args.title:
        ax.set_title(args.title, pad=16, fontsize=19, fontweight="bold")

    all_xyz = []
    interp_xyz = {}
    curve_coords: list[np.ndarray] = []
    for item in selected:
        coords = np.asarray(item["coords"], dtype=np.float64)
        interp_xyz[int(item["answer_index"])] = interpolate_path(coords, target_len=120)
        style = styles[int(item["answer_index"])]
        color = style["color"]
        all_xyz.append(coords)
        curve_coords.append(interp_xyz[int(item["answer_index"])])

        ax.plot(
            coords[:, 0],
            coords[:, 1],
            coords[:, 2],
            color=color,
            linewidth=3.3,
            alpha=0.98,
            solid_capstyle="round",
            label=style["label"],
            zorder=2,
        )
        add_direction_arrows(ax, coords, color)
        ax.scatter(
            coords[:, 0],
            coords[:, 1],
            coords[:, 2],
            s=26,
            color=color,
            edgecolors="#f7f4ef",
            linewidths=0.75,
            depthshade=False,
            zorder=3,
        )

        for turn_idx in turning_indices(coords, threshold_deg=args.turn_threshold_deg):
            ax.scatter(
                coords[turn_idx, 0],
                coords[turn_idx, 1],
                coords[turn_idx, 2],
                s=78,
                color=color,
                edgecolors="#ffffff",
                linewidths=1.15,
                depthshade=False,
                zorder=5,
            )

        ax.scatter(
            coords[0, 0],
            coords[0, 1],
            coords[0, 2],
            s=98,
            color=color,
            edgecolors="#ffffff",
            linewidths=1.4,
            depthshade=False,
            zorder=6,
        )
        ax.scatter(
            coords[-1, 0],
            coords[-1, 1],
            coords[-1, 2],
            s=112,
            color=color,
            edgecolors="#ffffff",
            linewidths=1.5,
            depthshade=False,
            zorder=7,
        )

    all_xyz = np.vstack(all_xyz)
    ranges = all_xyz.max(axis=0) - all_xyz.min(axis=0)
    pads = np.maximum(ranges * np.array([0.08, 0.10, 0.10]), np.array([8.0, 8.0, 8.0]))
    mins = all_xyz.min(axis=0) - pads
    maxs = all_xyz.max(axis=0) + pads
    ax.set_xlim(float(mins[0]), float(maxs[0]))
    ax.set_ylim(float(mins[1]), float(maxs[1]))
    ax.set_zlim(float(mins[2]), float(maxs[2]))

    ax.set_xlabel("")
    ax.set_ylabel("")
    ax.set_zlabel("")
    if args.elev is None or args.azim is None:
        auto_elev, auto_azim = choose_best_view(
            interp_xyz[args.answer_indexes[0]],
            interp_xyz[args.answer_indexes[1]],
            interp_xyz[args.answer_indexes[2]],
        )
        elev = auto_elev if args.elev is None else args.elev
        azim = auto_azim if args.azim is None else args.azim
    else:
        elev, azim = args.elev, args.azim
    ax.view_init(elev=elev, azim=azim)

    pane_color = (0.995, 0.992, 0.985, 1.0)
    for axis in [ax.xaxis, ax.yaxis, ax.zaxis]:
        axis.pane.set_facecolor(pane_color)
        axis.pane.set_edgecolor("#ddd7ce")
    ax.grid(True, alpha=0.16)
    ax.tick_params(axis="x", labelsize=14, width=1.2, pad=4)
    ax.tick_params(axis="y", labelsize=14, width=1.2, pad=4)
    ax.tick_params(axis="z", labelsize=14, width=1.2, pad=4)
    if args.show_legend:
        ax.legend(loc="upper right", frameon=True, facecolor="#fffdf9", edgecolor="#d8d0c7")

    fig.tight_layout()
    fig.canvas.draw()
    for tick in ax.get_xticklabels() + ax.get_yticklabels() + ax.get_zticklabels():
        tick.set_fontsize(14)
        tick.set_fontweight("bold")
    draw_corner_legend(ax, styles_in_order)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.output, dpi=240, bbox_inches="tight")
    plt.close(fig)
    print(args.output)


if __name__ == "__main__":
    main()
