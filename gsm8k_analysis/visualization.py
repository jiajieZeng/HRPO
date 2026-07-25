"""Plotting helpers for token-dynamics curves and hidden-state trajectories.

This file converts saved numeric summaries and 2D projections into simple PNG
figures for aggregate inspection and a small random sample of examples.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Ellipse
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401


def plot_metric_trajectory(
    values: Sequence[float],
    ylabel: str,
    title: str,
    output_path: Path,
) -> None:
    """Render a per-token-transition metric curve."""

    plt.figure(figsize=(8, 4))
    plt.plot(range(1, len(values) + 1), values, marker="o", linewidth=1.5)
    plt.xlabel("Token transition index")
    plt.ylabel(ylabel)
    plt.title(title)
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(output_path, dpi=160)
    plt.close()


def _add_trajectory_arrows(
    xs: Sequence[float],
    ys: Sequence[float],
    *,
    color: str = "C0",
    step: int = 1,
    alpha: float = 0.35,
    width: float = 0.0025,
    zorder: int = 3,
) -> None:
    if len(xs) < 2:
        return

    for index in range(0, len(xs) - 1, max(1, step)):
        dx = xs[index + 1] - xs[index]
        dy = ys[index + 1] - ys[index]
        if dx == 0.0 and dy == 0.0:
            continue
        plt.arrow(
            xs[index],
            ys[index],
            dx,
            dy,
            length_includes_head=True,
            head_width=0.03,
            head_length=0.05,
            linewidth=0.0,
            fc=color,
            ec=color,
            alpha=alpha,
            width=width,
            zorder=zorder,
        )


def _smooth_xy_coordinates(
    coordinates: Sequence[Sequence[float]],
    *,
    window_size: int = 5,
    rounds: int = 2,
) -> np.ndarray:
    """Apply repeated moving-average smoothing while preserving endpoints."""

    xy = np.asarray(coordinates, dtype=np.float32)
    if xy.shape[0] <= 2:
        return xy

    window_size = max(1, int(window_size))
    if window_size % 2 == 0:
        window_size += 1
    radius = window_size // 2
    smoothed = xy.copy()
    start_point = xy[0].copy()
    end_point = xy[-1].copy()

    for _ in range(max(0, int(rounds))):
        padded = np.pad(smoothed, ((radius, radius), (0, 0)), mode="edge")
        updated = np.zeros_like(smoothed)
        for index in range(smoothed.shape[0]):
            updated[index] = padded[index : index + window_size].mean(axis=0)
        smoothed = updated

    smoothed[0] = start_point
    smoothed[-1] = end_point
    return smoothed


def plot_projection_trajectory(
    coordinates: Sequence[Sequence[float]],
    output_path: Path,
    *,
    title: str = "Response Hidden-State Trajectory",
    arrow_step: int = 1,
) -> None:
    """Render a 2D response-only hidden-state trajectory."""

    if not coordinates:
        return
    xs = [point[0] for point in coordinates]
    ys = [point[1] for point in coordinates]

    plt.figure(figsize=(6, 6))
    plt.plot(xs, ys, linewidth=1.25, alpha=0.8, color="C0")
    _add_trajectory_arrows(xs, ys, step=arrow_step)
    plt.scatter(xs[0], ys[0], s=36, color="C2", label="Start", zorder=4)
    plt.scatter(xs[-1], ys[-1], s=36, color="C3", label="End", zorder=4)
    plt.scatter(xs, ys, s=12, color="C0", alpha=0.65, zorder=3)
    plt.xlabel("Projection 1")
    plt.ylabel("Projection 2")
    plt.title(title)
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(output_path, dpi=160)
    plt.close()


def plot_question_answer_trajectories(
    trajectories: Sequence[dict[str, object]],
    output_path: Path,
    *,
    title: str,
    arrow_step: int = 1,
    smooth_window: int = 5,
    smooth_rounds: int = 2,
    footer_lines: Sequence[str] | None = None,
) -> None:
    """Render up to eight answer trajectories for one question on the same 2D plane."""

    non_empty = [
        trajectory
        for trajectory in trajectories
        if isinstance(trajectory.get("coordinates"), Sequence) and len(trajectory["coordinates"]) > 0
    ]
    if not non_empty:
        return

    footer_lines = [line for line in (footer_lines or []) if line.strip()]
    colors = plt.cm.get_cmap("tab10", max(8, len(non_empty)))
    figure_height = 8.0 + min(3.5, 0.34 * len(footer_lines))
    fig, ax = plt.subplots(figsize=(8, figure_height))
    for index, trajectory in enumerate(non_empty):
        coordinates = _smooth_xy_coordinates(
            trajectory["coordinates"],
            window_size=max(1, smooth_window),
            rounds=max(0, smooth_rounds),
        )
        xs = coordinates[:, 0].tolist()
        ys = coordinates[:, 1].tolist()
        color = colors(index)
        correct = bool(trajectory.get("correct", False))
        label = f"A{int(trajectory['answer_index'])} {'correct' if correct else 'wrong'}"
        line_style = "-" if correct else "--"

        ax.plot(xs, ys, linewidth=1.8, alpha=0.95, color=color, linestyle=line_style, label=label)
        _add_trajectory_arrows(
            xs,
            ys,
            color=color,
            step=max(1, arrow_step),
            alpha=0.4,
            width=0.0018,
            zorder=3,
        )
        if len(xs) > 2:
            ax.scatter(
                xs[1:-1],
                ys[1:-1],
                s=18,
                color=color,
                marker="o",
                edgecolors="white",
                linewidths=0.35,
                alpha=0.9,
                zorder=4,
            )
        ax.scatter(xs[0], ys[0], s=42, color=color, marker="o", edgecolors="black", linewidths=0.4, zorder=4)
        ax.scatter(xs[-1], ys[-1], s=56, color=color, marker="X", edgecolors="black", linewidths=0.4, zorder=5)

    ax.scatter([], [], s=42, color="white", edgecolors="black", marker="o", label="Start")
    ax.scatter([], [], s=56, color="white", edgecolors="black", marker="X", label="End")
    ax.set_xlabel("PCA 1")
    ax.set_ylabel("PCA 2")
    ax.set_title(title)
    ax.legend(loc="best", fontsize=9)
    ax.grid(alpha=0.3)

    bottom_margin = 0.12
    if footer_lines:
        bottom_margin = min(0.42, 0.14 + 0.028 * len(footer_lines))
        footer_text = "\n".join(footer_lines)
        fig.text(
            0.02,
            0.02,
            footer_text,
            ha="left",
            va="bottom",
            fontsize=8,
            family="monospace",
        )

    fig.subplots_adjust(left=0.1, right=0.98, top=0.94, bottom=bottom_margin)
    fig.savefig(output_path, dpi=180)
    plt.close(fig)


def plot_aggregate_projection_trajectory(
    trajectories: Sequence[Sequence[Sequence[float]]],
    output_path: Path,
    *,
    title: str = "Aggregate Response Hidden-State Trajectories",
    arrow_step: int = 8,
    line_alpha: float = 0.08,
) -> None:
    """Render many response trajectories in one shared 2D projection."""

    non_empty = [trajectory for trajectory in trajectories if trajectory]
    if not non_empty:
        return

    plt.figure(figsize=(8, 8))
    for trajectory in non_empty:
        xs = [point[0] for point in trajectory]
        ys = [point[1] for point in trajectory]
        plt.plot(xs, ys, linewidth=0.8, alpha=line_alpha, color="C0")
        _add_trajectory_arrows(xs, ys, step=arrow_step, alpha=min(0.2, line_alpha * 2.5), width=0.0018, zorder=2)

    starts_x = [trajectory[0][0] for trajectory in non_empty]
    starts_y = [trajectory[0][1] for trajectory in non_empty]
    ends_x = [trajectory[-1][0] for trajectory in non_empty]
    ends_y = [trajectory[-1][1] for trajectory in non_empty]
    plt.scatter(starts_x, starts_y, s=12, color="C2", alpha=0.45, label="Start", zorder=4)
    plt.scatter(ends_x, ends_y, s=12, color="C3", alpha=0.45, label="End", zorder=4)
    plt.xlabel("Projection 1")
    plt.ylabel("Projection 2")
    plt.title(title)
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(output_path, dpi=160)
    plt.close()


def plot_mean_std_projection_trajectory(
    trajectories: Sequence[Sequence[Sequence[float]]],
    output_path: Path,
    *,
    title: str = "Aggregate Response PCA Mean Trajectory",
    grid_size: int = 100,
    ellipse_step: int = 8,
) -> None:
    """Render a mean 2D trajectory with per-position std ellipses."""

    non_empty = [np.asarray(trajectory, dtype=np.float32) for trajectory in trajectories if len(trajectory) > 0]
    if not non_empty:
        return

    target_x = np.linspace(0.0, 1.0, grid_size)
    resampled = []
    for trajectory in non_empty:
        if trajectory.shape[0] == 1:
            resampled.append(np.repeat(trajectory, grid_size, axis=0))
            continue
        source_x = np.linspace(0.0, 1.0, trajectory.shape[0])
        resampled_x = np.interp(target_x, source_x, trajectory[:, 0])
        resampled_y = np.interp(target_x, source_x, trajectory[:, 1])
        resampled.append(np.stack([resampled_x, resampled_y], axis=1))

    stacked = np.stack(resampled, axis=0)
    mean_points = stacked.mean(axis=0)
    std_x = stacked[:, :, 0].std(axis=0)
    std_y = stacked[:, :, 1].std(axis=0)

    xs = mean_points[:, 0].tolist()
    ys = mean_points[:, 1].tolist()
    plt.figure(figsize=(8, 8))
    plt.plot(xs, ys, linewidth=2.2, color="C0", label="Mean trajectory", zorder=3)
    _add_trajectory_arrows(xs, ys, step=max(1, ellipse_step // 2), alpha=0.45, width=0.0018, zorder=4)
    plt.scatter(xs[0], ys[0], s=36, color="C2", label="Mean start", zorder=5)
    plt.scatter(xs[-1], ys[-1], s=36, color="C3", label="Mean end", zorder=5)

    ax = plt.gca()
    for index in range(0, grid_size, max(1, ellipse_step)):
        ellipse = Ellipse(
            (mean_points[index, 0], mean_points[index, 1]),
            width=max(1e-6, 2.0 * std_x[index]),
            height=max(1e-6, 2.0 * std_y[index]),
            facecolor="C0",
            edgecolor="none",
            alpha=0.12,
            zorder=2,
        )
        ax.add_patch(ellipse)

    plt.xlabel("Projection 1")
    plt.ylabel("Projection 2")
    plt.title(title)
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(output_path, dpi=160)
    plt.close()


def _normalized_positions(length: int) -> np.ndarray:
    if length <= 1:
        return np.zeros((length,), dtype=np.float32)
    return np.linspace(0.0, 1.0, length, dtype=np.float32)


def plot_projection_trajectory_3d(
    coordinates: Sequence[Sequence[float]],
    output_path: Path,
    *,
    title: str = "Response Hidden-State Trajectory (3D)",
    arrow_step: int = 1,
) -> None:
    """Render a 3D response-only trajectory with normalized token position as z."""

    if not coordinates:
        return
    xy = np.asarray(coordinates, dtype=np.float32)
    xs = xy[:, 0]
    ys = xy[:, 1]
    zs = _normalized_positions(len(coordinates))

    fig = plt.figure(figsize=(7, 6))
    ax = fig.add_subplot(111, projection="3d")
    ax.plot(xs, ys, zs, linewidth=1.25, alpha=0.85, color="C0")
    ax.scatter(xs[0], ys[0], zs[0], s=36, color="C2", label="Start")
    ax.scatter(xs[-1], ys[-1], zs[-1], s=36, color="C3", label="End")
    ax.scatter(xs, ys, zs, s=10, color="C0", alpha=0.45)
    for index in range(0, len(xs) - 1, max(1, arrow_step)):
        dx = xs[index + 1] - xs[index]
        dy = ys[index + 1] - ys[index]
        dz = zs[index + 1] - zs[index]
        ax.quiver(xs[index], ys[index], zs[index], dx, dy, dz, arrow_length_ratio=0.18, color="C0", alpha=0.35)

    ax.set_xlabel("Projection 1")
    ax.set_ylabel("Projection 2")
    ax.set_zlabel("Normalized position")
    ax.set_title(title)
    ax.legend()
    plt.tight_layout()
    plt.savefig(output_path, dpi=160)
    plt.close()


def plot_mean_std_projection_trajectory_3d(
    trajectories: Sequence[Sequence[Sequence[float]]],
    output_path: Path,
    *,
    title: str = "Aggregate Response PCA Mean Trajectory (3D)",
    grid_size: int = 100,
) -> None:
    """Render mean 3D trajectory with z as normalized token position and xy std bands."""

    non_empty = [np.asarray(trajectory, dtype=np.float32) for trajectory in trajectories if len(trajectory) > 0]
    if not non_empty:
        return

    target_pos = np.linspace(0.0, 1.0, grid_size, dtype=np.float32)
    resampled = []
    for trajectory in non_empty:
        if trajectory.shape[0] == 1:
            resampled.append(np.repeat(trajectory, grid_size, axis=0))
            continue
        source_pos = np.linspace(0.0, 1.0, trajectory.shape[0], dtype=np.float32)
        resampled_x = np.interp(target_pos, source_pos, trajectory[:, 0])
        resampled_y = np.interp(target_pos, source_pos, trajectory[:, 1])
        resampled.append(np.stack([resampled_x, resampled_y], axis=1))

    stacked = np.stack(resampled, axis=0)
    mean_points = stacked.mean(axis=0)
    std_x = stacked[:, :, 0].std(axis=0)
    std_y = stacked[:, :, 1].std(axis=0)

    fig = plt.figure(figsize=(8, 7))
    ax = fig.add_subplot(111, projection="3d")
    xs = mean_points[:, 0]
    ys = mean_points[:, 1]
    zs = target_pos
    ax.plot(xs, ys, zs, linewidth=2.0, color="C0", label="Mean trajectory")
    ax.scatter(xs[0], ys[0], zs[0], s=36, color="C2", label="Mean start")
    ax.scatter(xs[-1], ys[-1], zs[-1], s=36, color="C3", label="Mean end")
    for index in range(0, grid_size, max(1, grid_size // 16)):
        ax.plot(
            [xs[index] - std_x[index], xs[index] + std_x[index]],
            [ys[index], ys[index]],
            [zs[index], zs[index]],
            color="C0",
            alpha=0.18,
        )
        ax.plot(
            [xs[index], xs[index]],
            [ys[index] - std_y[index], ys[index] + std_y[index]],
            [zs[index], zs[index]],
            color="C0",
            alpha=0.18,
        )
    for index in range(0, grid_size - 1, max(1, grid_size // 32)):
        dx = xs[index + 1] - xs[index]
        dy = ys[index + 1] - ys[index]
        dz = zs[index + 1] - zs[index]
        ax.quiver(xs[index], ys[index], zs[index], dx, dy, dz, arrow_length_ratio=0.18, color="C0", alpha=0.35)

    ax.set_xlabel("Projection 1")
    ax.set_ylabel("Projection 2")
    ax.set_zlabel("Normalized position")
    ax.set_title(title)
    ax.legend()
    plt.tight_layout()
    plt.savefig(output_path, dpi=160)
    plt.close()


def _smooth_grid(values: np.ndarray, rounds: int = 2) -> np.ndarray:
    if values.size == 0:
        return values
    kernel = np.asarray(
        [
            [1.0, 2.0, 1.0],
            [2.0, 4.0, 2.0],
            [1.0, 2.0, 1.0],
        ],
        dtype=np.float32,
    )
    kernel /= kernel.sum()
    smoothed = values.astype(np.float32, copy=True)
    for _ in range(max(0, rounds)):
        padded = np.pad(smoothed, ((1, 1), (1, 1)), mode="edge")
        updated = np.zeros_like(smoothed)
        for row in range(smoothed.shape[0]):
            for col in range(smoothed.shape[1]):
                window = padded[row : row + 3, col : col + 3]
                updated[row, col] = float(np.sum(window * kernel))
        smoothed = updated
    return smoothed


def _trajectory_points_with_position(
    trajectories: Sequence[Sequence[Sequence[float]]],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    xs_list: list[np.ndarray] = []
    ys_list: list[np.ndarray] = []
    zs_list: list[np.ndarray] = []
    for trajectory in trajectories:
        if len(trajectory) == 0:
            continue
        xy = np.asarray(trajectory, dtype=np.float32)
        xs_list.append(xy[:, 0])
        ys_list.append(xy[:, 1])
        zs_list.append(_normalized_positions(xy.shape[0]))
    if not xs_list:
        empty = np.asarray([], dtype=np.float32)
        return empty, empty, empty
    return np.concatenate(xs_list), np.concatenate(ys_list), np.concatenate(zs_list)


def plot_density_surface(
    trajectories: Sequence[Sequence[Sequence[float]]],
    output_path: Path,
    *,
    title: str = "Response Hidden-State Density Surface",
    bins: int = 80,
    smooth_rounds: int = 2,
) -> None:
    """Render a mountain-like surface where height is projected token density."""

    xs, ys, _ = _trajectory_points_with_position(trajectories)
    if xs.size == 0:
        return
    density, x_edges, y_edges = np.histogram2d(xs, ys, bins=bins)
    density = _smooth_grid(density.T, rounds=smooth_rounds)
    x_centers = 0.5 * (x_edges[:-1] + x_edges[1:])
    y_centers = 0.5 * (y_edges[:-1] + y_edges[1:])
    grid_x, grid_y = np.meshgrid(x_centers, y_centers)

    fig = plt.figure(figsize=(9, 7))
    ax = fig.add_subplot(111, projection="3d")
    ax.plot_surface(grid_x, grid_y, density, cmap="terrain", linewidth=0, antialiased=True, alpha=0.95)
    ax.set_xlabel("Projection 1")
    ax.set_ylabel("Projection 2")
    ax.set_zlabel("Token density")
    ax.set_title(title)
    plt.tight_layout()
    plt.savefig(output_path, dpi=160)
    plt.close()


def plot_position_surface(
    trajectories: Sequence[Sequence[Sequence[float]]],
    output_path: Path,
    *,
    title: str = "Response Normalized Position Surface",
    bins: int = 80,
    smooth_rounds: int = 2,
) -> None:
    """Render a surface where height is mean normalized token position in PCA space."""

    xs, ys, zs = _trajectory_points_with_position(trajectories)
    if xs.size == 0:
        return
    count_grid, x_edges, y_edges = np.histogram2d(xs, ys, bins=bins)
    z_sum_grid, _, _ = np.histogram2d(xs, ys, bins=[x_edges, y_edges], weights=zs)
    mean_z = np.divide(z_sum_grid, np.maximum(count_grid, 1.0), where=count_grid > 0)
    mean_z = _smooth_grid(mean_z.T, rounds=smooth_rounds)
    mask = _smooth_grid((count_grid > 0).astype(np.float32).T, rounds=1) > 0
    mean_z = np.where(mask, mean_z, np.nan)
    x_centers = 0.5 * (x_edges[:-1] + x_edges[1:])
    y_centers = 0.5 * (y_edges[:-1] + y_edges[1:])
    grid_x, grid_y = np.meshgrid(x_centers, y_centers)

    fig = plt.figure(figsize=(9, 7))
    ax = fig.add_subplot(111, projection="3d")
    surface = ax.plot_surface(
        grid_x,
        grid_y,
        mean_z,
        cmap="viridis",
        linewidth=0,
        antialiased=True,
        alpha=0.95,
    )
    fig.colorbar(surface, ax=ax, shrink=0.65, pad=0.08, label="Mean normalized position")
    ax.set_xlabel("Projection 1")
    ax.set_ylabel("Projection 2")
    ax.set_zlabel("Mean normalized position")
    ax.set_title(title)
    plt.tight_layout()
    plt.savefig(output_path, dpi=160)
    plt.close()


def plot_aggregate_metric_trajectory(
    value_sequences: Sequence[Sequence[float]],
    ylabel: str,
    title: str,
    output_path: Path,
    grid_size: int = 100,
) -> None:
    """Render an aggregate mean/std curve after resampling variable-length sequences."""

    non_empty = [list(seq) for seq in value_sequences if len(seq) > 0]
    if not non_empty:
        return

    target_x = np.linspace(0.0, 1.0, grid_size)
    resampled = []
    for seq in non_empty:
        if len(seq) == 1:
            resampled.append(np.full(grid_size, seq[0], dtype=np.float32))
            continue
        source_x = np.linspace(0.0, 1.0, len(seq))
        resampled.append(np.interp(target_x, source_x, np.asarray(seq, dtype=np.float32)))

    stacked = np.stack(resampled, axis=0)
    mean_values = stacked.mean(axis=0)
    std_values = stacked.std(axis=0)

    plt.figure(figsize=(8, 4))
    plt.plot(target_x, mean_values, linewidth=2.0, label="Mean")
    plt.fill_between(target_x, mean_values - std_values, mean_values + std_values, alpha=0.2, label="Std")
    plt.xlabel("Normalized token position")
    plt.ylabel(ylabel)
    plt.title(title)
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(output_path, dpi=160)
    plt.close()
