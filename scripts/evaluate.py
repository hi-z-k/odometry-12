#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

QUAT_NORM_TOL = 1e-2
MIN_POSES = 2
MIN_ALIGN_POSES = 3
DEFAULT_TOLERANCE_S = 0.02
DEFAULT_RPE_DELTA = 1.0
DEFAULT_RPE_UNIT = "s"
GAP_FACTOR = 3.0
RPE_REL_TOL = 0.1
PARKING_SEGMENTS_M = (1, 2, 5, 10, 20, 50, 100)


@dataclass(frozen=True)
class Trajectory:
    timestamps: np.ndarray
    positions: np.ndarray
    rotations: np.ndarray
    raw_count: int


@dataclass(frozen=True)
class GapStats:
    start_s: float
    end_s: float
    span_s: float
    median_dt_s: float
    max_gap_s: float
    gap_count: int
    gap_threshold_s: float


@dataclass(frozen=True)
class MatchResult:
    est_indices: np.ndarray
    ref_indices: np.ndarray
    abs_diffs_s: np.ndarray


@dataclass(frozen=True)
class SummaryStats:
    rmse: float
    mean: float
    median: float
    std: float
    min_val: float
    max_val: float


@dataclass(frozen=True)
class RpeResult:
    trans_errors_m: np.ndarray
    rot_errors_rad: np.ndarray
    intervals: np.ndarray
    pair_count: int


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate a TUM odometry run against TUM ground truth."
    )
    parser.add_argument("run_dir", type=Path, help="Run directory containing poses.tum")
    parser.add_argument("ground_truth", type=Path, help="Ground truth TUM trajectory file")
    parser.add_argument(
        "--tolerance",
        type=float,
        default=DEFAULT_TOLERANCE_S,
        help="Maximum absolute timestamp difference in seconds (default: %(default)s)",
    )
    parser.add_argument(
        "--rpe-delta",
        type=float,
        default=DEFAULT_RPE_DELTA,
        help="RPE interval value (default: %(default)s)",
    )
    parser.add_argument(
        "--rpe-unit",
        choices=("s", "m", "frames"),
        default=DEFAULT_RPE_UNIT,
        help="RPE interval unit (default: %(default)s)",
    )
    parser.add_argument(
        "--align",
        choices=("se3", "none"),
        default="se3",
        help="Trajectory alignment mode (default: %(default)s)",
    )
    parser.add_argument(
        "--backend",
        choices=("auto", "evo", "numpy"),
        default="auto",
        help="SE(3) alignment backend (default: %(default)s)",
    )
    parser.add_argument("--est-frame", type=str, default=None, help="Estimated trajectory frame name")
    parser.add_argument("--ref-frame", type=str, default=None, help="Reference trajectory frame name")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Output directory for metrics.csv and trajectory.pdf (default: RUN_DIR)",
    )
    return parser.parse_args(argv)


def validate_args(args: argparse.Namespace) -> None:
    if not args.run_dir.is_dir():
        raise FileNotFoundError(f"RUN_DIR does not exist or is not a directory: {args.run_dir}")
    poses_path = args.run_dir / "poses.tum"
    if not poses_path.is_file():
        raise FileNotFoundError(f"Missing poses.tum in RUN_DIR: {poses_path}")
    if not args.ground_truth.is_file():
        raise FileNotFoundError(f"Ground truth file does not exist: {args.ground_truth}")
    if not math.isfinite(args.tolerance) or args.tolerance <= 0.0:
        raise ValueError(f"Timestamp tolerance must be finite and positive, got {args.tolerance}")
    if not math.isfinite(args.rpe_delta) or args.rpe_delta <= 0.0:
        raise ValueError(f"RPE delta must be finite and positive, got {args.rpe_delta}")
    if args.rpe_unit == "frames" and (args.rpe_delta < 1.0 or not float(args.rpe_delta).is_integer()):
        raise ValueError(f"RPE delta for unit 'frames' must be an integer >= 1, got {args.rpe_delta}")


def load_manifest_metadata(run_dir: Path) -> dict[str, str]:
    manifest_path = run_dir / "manifest.json"
    if not manifest_path.is_file():
        return {}
    try:
        raw = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"Invalid manifest.json at {manifest_path}: {exc}") from exc
    if not isinstance(raw, dict):
        return {}
    metadata: dict[str, str] = {}
    for key in ("run_id", "est_frame", "ref_frame", "fixed_frame", "frame_id"):
        value = raw.get(key)
        if isinstance(value, str) and value.strip():
            metadata[key] = value.strip()
    return metadata


def quaternion_xyzw_to_matrix(quat: tuple[float, float, float, float], path: Path, line_number: int) -> np.ndarray:
    qx, qy, qz, qw = quat
    norm = math.sqrt(qx * qx + qy * qy + qz * qz + qw * qw)
    if norm < 1e-6:
        raise ValueError(f"{path}:{line_number}: quaternion norm is near zero ({norm:.3e})")
    if abs(norm - 1.0) > QUAT_NORM_TOL:
        raise ValueError(
            f"{path}:{line_number}: quaternion is not unit length (norm={norm:.6f}, tol={QUAT_NORM_TOL})"
        )
    x = qx / norm
    y = qy / norm
    z = qz / norm
    w = qw / norm
    return np.array(
        [
            [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - z * w), 2.0 * (x * z + y * w)],
            [2.0 * (x * y + z * w), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - x * w)],
            [2.0 * (x * z - y * w), 2.0 * (y * z + x * w), 1.0 - 2.0 * (x * x + y * y)],
        ],
        dtype=np.float64,
    )


def parse_tum_line(line: str, path: Path, line_number: int) -> tuple[float, list[float], np.ndarray]:
    tokens = line.split()
    if len(tokens) != 8:
        raise ValueError(f"{path}:{line_number}: expected 8 TUM fields, got {len(tokens)}")
    try:
        values = [float(token) for token in tokens]
    except ValueError as exc:
        raise ValueError(f"{path}:{line_number}: non-numeric field in TUM row") from exc
    if not all(math.isfinite(value) for value in values):
        raise ValueError(f"{path}:{line_number}: non-finite value in TUM row")
    timestamp = values[0]
    if timestamp < 0.0:
        raise ValueError(f"{path}:{line_number}: negative timestamp {timestamp}")
    rotation = quaternion_xyzw_to_matrix((values[4], values[5], values[6], values[7]), path, line_number)
    return timestamp, values[1:4], rotation


def load_tum_trajectory(path: Path) -> Trajectory:
    timestamps: list[float] = []
    positions: list[list[float]] = []
    rotations: list[np.ndarray] = []
    prev_timestamp: float | None = None
    with path.open("r", encoding="utf-8") as handle:
        for line_number, raw_line in enumerate(handle, start=1):
            stripped = raw_line.strip()
            if not stripped or stripped.startswith("#"):
                continue
            timestamp, position, rotation = parse_tum_line(stripped, path, line_number)
            if prev_timestamp is not None:
                if timestamp == prev_timestamp:
                    raise ValueError(f"{path}:{line_number}: duplicate timestamp {timestamp}")
                if timestamp < prev_timestamp:
                    raise ValueError(
                        f"{path}:{line_number}: non-monotonic timestamp {timestamp} < {prev_timestamp}"
                    )
            prev_timestamp = timestamp
            timestamps.append(timestamp)
            positions.append(position)
            rotations.append(rotation)
    if len(timestamps) < MIN_POSES:
        raise ValueError(f"{path}: expected at least {MIN_POSES} poses, found {len(timestamps)}")
    return Trajectory(
        timestamps=np.asarray(timestamps, dtype=np.float64),
        positions=np.asarray(positions, dtype=np.float64),
        rotations=np.asarray(rotations, dtype=np.float64),
        raw_count=len(timestamps),
    )


def compute_gap_stats(timestamps: np.ndarray) -> GapStats:
    diffs = np.diff(timestamps)
    median_dt = float(np.median(diffs))
    max_gap = float(np.max(diffs))
    threshold = GAP_FACTOR * median_dt if median_dt > 0.0 else 0.0
    gap_count = int(np.sum(diffs > threshold)) if diffs.size > 1 and threshold > 0.0 else 0
    return GapStats(
        start_s=float(timestamps[0]),
        end_s=float(timestamps[-1]),
        span_s=float(timestamps[-1] - timestamps[0]),
        median_dt_s=median_dt,
        max_gap_s=max_gap,
        gap_count=gap_count,
        gap_threshold_s=threshold,
    )


def associate_timestamps(est_ts: np.ndarray, ref_ts: np.ndarray, max_diff_s: float) -> MatchResult:
    candidates: list[tuple[float, int, int]] = []
    ref_start = 0
    ref_count = ref_ts.shape[0]
    for est_idx, t_est in enumerate(est_ts):
        while ref_start < ref_count and ref_ts[ref_start] < t_est - max_diff_s:
            ref_start += 1
        ref_idx = ref_start
        while ref_idx < ref_count and ref_ts[ref_idx] <= t_est + max_diff_s:
            candidates.append((abs(float(t_est - ref_ts[ref_idx])), est_idx, ref_idx))
            ref_idx += 1
    candidates.sort(key=lambda item: (item[0], item[1], item[2]))
    used_est: set[int] = set()
    used_ref: set[int] = set()
    pairs: list[tuple[int, int, float]] = []
    for diff, est_idx, ref_idx in candidates:
        if est_idx in used_est or ref_idx in used_ref:
            continue
        used_est.add(est_idx)
        used_ref.add(ref_idx)
        pairs.append((est_idx, ref_idx, diff))
    if len(pairs) < MIN_POSES:
        raise ValueError(
            f"Found only {len(pairs)} matched poses within tolerance {max_diff_s:.6f} s "
            f"(estimated range [{est_ts[0]:.6f}, {est_ts[-1]:.6f}] s, "
            f"reference range [{ref_ts[0]:.6f}, {ref_ts[-1]:.6f}] s)"
        )
    pairs.sort(key=lambda item: item[0])
    return MatchResult(
        est_indices=np.asarray([item[0] for item in pairs], dtype=np.int64),
        ref_indices=np.asarray([item[1] for item in pairs], dtype=np.int64),
        abs_diffs_s=np.asarray([item[2] for item in pairs], dtype=np.float64),
    )


def slice_trajectory(traj: Trajectory, indices: np.ndarray) -> Trajectory:
    return Trajectory(
        timestamps=traj.timestamps[indices],
        positions=traj.positions[indices],
        rotations=traj.rotations[indices],
        raw_count=traj.raw_count,
    )


def compute_se3_alignment_numpy(est_positions: np.ndarray, ref_positions: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    if est_positions.shape[0] < MIN_ALIGN_POSES:
        raise ValueError(f"SE(3) alignment requires at least {MIN_ALIGN_POSES} matched poses")
    mu_est = np.mean(est_positions, axis=0)
    mu_ref = np.mean(ref_positions, axis=0)
    est_centered = est_positions - mu_est
    ref_centered = ref_positions - mu_ref
    if float(np.linalg.norm(est_centered)) < 1e-12 or float(np.linalg.norm(ref_centered)) < 1e-12:
        raise ValueError("Cannot compute SE(3) alignment for degenerate trajectory with zero position spread")
    covariance = (ref_centered.T @ est_centered) / float(est_positions.shape[0])
    u_mat, _, vt_mat = np.linalg.svd(covariance)
    signs = np.eye(3, dtype=np.float64)
    if float(np.linalg.det(u_mat @ vt_mat)) < 0.0:
        signs[2, 2] = -1.0
    rotation = u_mat @ signs @ vt_mat
    translation = mu_ref - rotation @ mu_est
    return rotation, translation


def compute_se3_alignment_evo(est_positions: np.ndarray, ref_positions: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    from evo.core import geometry as evo_geometry

    if est_positions.shape[0] < MIN_ALIGN_POSES:
        raise ValueError(f"SE(3) alignment requires at least {MIN_ALIGN_POSES} matched poses")
    est_centered = est_positions - np.mean(est_positions, axis=0)
    ref_centered = ref_positions - np.mean(ref_positions, axis=0)
    if float(np.linalg.norm(est_centered)) < 1e-12 or float(np.linalg.norm(ref_centered)) < 1e-12:
        raise ValueError("Cannot compute SE(3) alignment for degenerate trajectory with zero position spread")
    rotation, translation, _ = evo_geometry.umeyama_alignment(est_positions.T, ref_positions.T, False)
    return np.asarray(rotation, dtype=np.float64), np.asarray(translation, dtype=np.float64)


def resolve_alignment(
    est_positions: np.ndarray,
    ref_positions: np.ndarray,
    align_mode: str,
    requested_backend: str,
) -> tuple[np.ndarray, np.ndarray, str]:
    if align_mode == "none":
        return np.eye(3, dtype=np.float64), np.zeros(3, dtype=np.float64), "none"
    if requested_backend == "numpy":
        rotation, translation = compute_se3_alignment_numpy(est_positions, ref_positions)
        return rotation, translation, "numpy"
    if requested_backend == "evo":
        try:
            rotation, translation = compute_se3_alignment_evo(est_positions, ref_positions)
        except ImportError as exc:
            raise ImportError("Requested backend 'evo' is not installed in this Python environment") from exc
        return rotation, translation, "evo"
    try:
        rotation, translation = compute_se3_alignment_evo(est_positions, ref_positions)
        return rotation, translation, "evo"
    except ImportError:
        rotation, translation = compute_se3_alignment_numpy(est_positions, ref_positions)
        return rotation, translation, "numpy"


def apply_se3_transform(traj: Trajectory, rotation: np.ndarray, translation: np.ndarray) -> Trajectory:
    aligned_positions = traj.positions @ rotation.T + translation
    aligned_rotations = np.einsum("ij,njk->nik", rotation, traj.rotations)
    return Trajectory(
        timestamps=traj.timestamps.copy(),
        positions=aligned_positions,
        rotations=aligned_rotations,
        raw_count=traj.raw_count,
    )


def rotation_angle_rad(matrix: np.ndarray) -> float:
    vee = np.array(
        [
            matrix[2, 1] - matrix[1, 2],
            matrix[0, 2] - matrix[2, 0],
            matrix[1, 0] - matrix[0, 1],
        ],
        dtype=np.float64,
    )
    sine = 0.5 * float(np.linalg.norm(vee))
    cosine = 0.5 * (float(np.trace(matrix)) - 1.0)
    return math.atan2(sine, cosine)


def compute_ate_errors(est_traj: Trajectory, ref_traj: Trajectory) -> tuple[np.ndarray, np.ndarray]:
    trans_errors = np.linalg.norm(est_traj.positions - ref_traj.positions, axis=1)
    rot_errors = np.array(
        [
            rotation_angle_rad(ref_rot.T @ est_rot)
            for est_rot, ref_rot in zip(est_traj.rotations, ref_traj.rotations)
        ],
        dtype=np.float64,
    )
    return trans_errors, rot_errors


def compute_path_length(positions: np.ndarray) -> float:
    return float(np.sum(np.linalg.norm(np.diff(positions, axis=0), axis=1)))


def select_rpe_pairs(
    timestamps: np.ndarray,
    ref_positions: np.ndarray,
    delta: float,
    unit: str,
    max_diff_s: float,
) -> list[tuple[int, int, float]]:
    count = timestamps.shape[0]
    if unit == "frames":
        step = int(delta)
        if step >= count:
            raise ValueError(f"RPE frame delta {step} exceeds available matched poses ({count})")
        return [(idx, idx + step, float(step)) for idx in range(count - step)]
    if unit == "s":
        axis = timestamps
        pair_tol = min(0.5 * delta, max(max_diff_s, RPE_REL_TOL * delta))
        end_slack = min(max_diff_s, pair_tol)
    else:
        seg_lengths = np.linalg.norm(np.diff(ref_positions, axis=0), axis=1)
        axis = np.concatenate(([0.0], np.cumsum(seg_lengths)))
        pair_tol = min(0.5 * delta, RPE_REL_TOL * delta)
        end_slack = 0.0
    pairs: list[tuple[int, int, float]] = []
    for start_idx in range(count - 1):
        target = axis[start_idx] + delta
        if target > axis[-1] + end_slack:
            break
        insert_idx = int(np.searchsorted(axis, target, side="left"))
        best_idx: int | None = None
        best_error = float("inf")
        for cand_idx in (insert_idx - 1, insert_idx):
            if start_idx < cand_idx < count:
                actual = float(axis[cand_idx] - axis[start_idx])
                error = abs(actual - delta)
                if error < best_error:
                    best_error = error
                    best_idx = cand_idx
        if best_idx is not None and best_error <= pair_tol:
            pairs.append((start_idx, best_idx, float(axis[best_idx] - axis[start_idx])))
    if not pairs:
        raise ValueError(f"No valid RPE pairs found for delta={delta} {unit}")
    return pairs


def build_transform_matrix(rotation: np.ndarray, translation: np.ndarray) -> np.ndarray:
    matrix = np.eye(4, dtype=np.float64)
    matrix[:3, :3] = rotation
    matrix[:3, 3] = translation
    return matrix


def compute_rpe_errors(
    est_traj: Trajectory,
    ref_traj: Trajectory,
    delta: float,
    unit: str,
    max_diff_s: float,
) -> RpeResult:
    pairs = select_rpe_pairs(ref_traj.timestamps, ref_traj.positions, delta, unit, max_diff_s)
    trans_errors: list[float] = []
    rot_errors: list[float] = []
    intervals: list[float] = []
    for start_idx, end_idx, interval in pairs:
        t_est_i = build_transform_matrix(est_traj.rotations[start_idx], est_traj.positions[start_idx])
        t_est_j = build_transform_matrix(est_traj.rotations[end_idx], est_traj.positions[end_idx])
        t_ref_i = build_transform_matrix(ref_traj.rotations[start_idx], ref_traj.positions[start_idx])
        t_ref_j = build_transform_matrix(ref_traj.rotations[end_idx], ref_traj.positions[end_idx])
        delta_est = np.linalg.inv(t_est_i) @ t_est_j
        delta_ref = np.linalg.inv(t_ref_i) @ t_ref_j
        rel_error = np.linalg.inv(delta_ref) @ delta_est
        trans_errors.append(float(np.linalg.norm(rel_error[:3, 3])))
        rot_errors.append(rotation_angle_rad(rel_error[:3, :3]))
        intervals.append(interval)
    return RpeResult(
        trans_errors_m=np.asarray(trans_errors, dtype=np.float64),
        rot_errors_rad=np.asarray(rot_errors, dtype=np.float64),
        intervals=np.asarray(intervals, dtype=np.float64),
        pair_count=len(pairs),
    )


def summarize_errors(values: np.ndarray) -> SummaryStats:
    return SummaryStats(
        rmse=float(np.sqrt(np.mean(values * values))),
        mean=float(np.mean(values)),
        median=float(np.median(values)),
        std=float(np.std(values, ddof=0)),
        min_val=float(np.min(values)),
        max_val=float(np.max(values)),
    )


def segment_rpe_rows(est: Trajectory, ref: Trajectory) -> list[tuple[str, str, str]]:
    distances = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(ref.positions, axis=0), axis=1))]
    starts = np.arange(0, distances.size, 10)
    errors = []
    for length in PARKING_SEGMENTS_M:
        ends = np.searchsorted(distances, distances[starts] + length, side="right")
        valid = ends < distances.size
        first, last = starts[valid], ends[valid]
        ref_step = ref.positions[last] - ref.positions[first]
        est_step = est.positions[last] - est.positions[first]
        ref_local = np.einsum("nji,nj->ni", ref.rotations[first], ref_step)
        est_local = np.einsum("nji,nj->ni", est.rotations[first], est_step)
        errors.extend(100.0 * np.linalg.norm(est_local - ref_local, axis=1) / length)
    rows = [("segment_rpe_pair_count", str(len(errors)), "count")]
    if errors:
        rows.append(("segment_rpe_trans_mean_pct", format_float(float(np.mean(errors))), "%"))
    return rows


def format_float(value: float) -> str:
    return f"{value:.6f}"


def build_metric_rows(
    run_id: str,
    est_frame: str,
    ref_frame: str,
    align_mode: str,
    backend_used: str,
    tolerance_s: float,
    est_count: int,
    ref_count: int,
    match: MatchResult,
    est_gaps: GapStats,
    ref_gaps: GapStats,
    matched_gaps: GapStats,
    est_length_m: float,
    ref_length_m: float,
    align_rotation: np.ndarray,
    align_translation: np.ndarray,
    ate_trans: SummaryStats,
    ate_rot_deg: SummaryStats,
    rpe_delta: float,
    rpe_unit: str,
    rpe_result: RpeResult,
    rpe_trans: SummaryStats,
    rpe_rot_deg: SummaryStats,
) -> list[tuple[str, str, str]]:
    matched_count = int(match.est_indices.shape[0])
    align_angle_deg = math.degrees(rotation_angle_rad(align_rotation))
    return [
        ("run_id", run_id, "text"),
        ("est_frame", est_frame, "text"),
        ("ref_frame", ref_frame, "text"),
        ("alignment", align_mode, "text"),
        ("alignment_backend", backend_used, "text"),
        ("timestamp_tolerance_s", format_float(tolerance_s), "s"),
        ("est_pose_count", str(est_count), "count"),
        ("ref_pose_count", str(ref_count), "count"),
        ("matched_pose_count", str(matched_count), "count"),
        ("unmatched_est_count", str(est_count - matched_count), "count"),
        ("unmatched_ref_count", str(ref_count - matched_count), "count"),
        ("matched_est_fraction", format_float(matched_count / est_count), "ratio"),
        ("matched_ref_fraction", format_float(matched_count / ref_count), "ratio"),
        ("match_mean_abs_dt_s", format_float(float(np.mean(match.abs_diffs_s))), "s"),
        ("match_max_abs_dt_s", format_float(float(np.max(match.abs_diffs_s))), "s"),
        ("est_start_s", format_float(est_gaps.start_s), "s"),
        ("est_end_s", format_float(est_gaps.end_s), "s"),
        ("est_time_span_s", format_float(est_gaps.span_s), "s"),
        ("est_median_dt_s", format_float(est_gaps.median_dt_s), "s"),
        ("est_max_gap_s", format_float(est_gaps.max_gap_s), "s"),
        ("est_gap_count", str(est_gaps.gap_count), "count"),
        ("ref_start_s", format_float(ref_gaps.start_s), "s"),
        ("ref_end_s", format_float(ref_gaps.end_s), "s"),
        ("ref_time_span_s", format_float(ref_gaps.span_s), "s"),
        ("ref_median_dt_s", format_float(ref_gaps.median_dt_s), "s"),
        ("ref_max_gap_s", format_float(ref_gaps.max_gap_s), "s"),
        ("ref_gap_count", str(ref_gaps.gap_count), "count"),
        ("matched_start_s", format_float(matched_gaps.start_s), "s"),
        ("matched_end_s", format_float(matched_gaps.end_s), "s"),
        ("matched_time_span_s", format_float(matched_gaps.span_s), "s"),
        ("matched_max_gap_s", format_float(matched_gaps.max_gap_s), "s"),
        ("matched_gap_count", str(matched_gaps.gap_count), "count"),
        ("est_path_length_m", format_float(est_length_m), "m"),
        ("ref_path_length_m", format_float(ref_length_m), "m"),
        ("align_tx_m", format_float(float(align_translation[0])), "m"),
        ("align_ty_m", format_float(float(align_translation[1])), "m"),
        ("align_tz_m", format_float(float(align_translation[2])), "m"),
        ("align_rot_angle_deg", format_float(align_angle_deg), "deg"),
        ("ate_trans_rmse_m", format_float(ate_trans.rmse), "m"),
        ("ate_trans_mean_m", format_float(ate_trans.mean), "m"),
        ("ate_trans_median_m", format_float(ate_trans.median), "m"),
        ("ate_trans_std_m", format_float(ate_trans.std), "m"),
        ("ate_trans_min_m", format_float(ate_trans.min_val), "m"),
        ("ate_trans_max_m", format_float(ate_trans.max_val), "m"),
        ("ape_rot_rmse_deg", format_float(ate_rot_deg.rmse), "deg"),
        ("ape_rot_mean_deg", format_float(ate_rot_deg.mean), "deg"),
        ("ape_rot_median_deg", format_float(ate_rot_deg.median), "deg"),
        ("ape_rot_std_deg", format_float(ate_rot_deg.std), "deg"),
        ("ape_rot_min_deg", format_float(ate_rot_deg.min_val), "deg"),
        ("ape_rot_max_deg", format_float(ate_rot_deg.max_val), "deg"),
        ("rpe_delta", format_float(rpe_delta), rpe_unit),
        ("rpe_unit", rpe_unit, "text"),
        ("rpe_pair_count", str(rpe_result.pair_count), "count"),
        ("rpe_min_interval", format_float(float(np.min(rpe_result.intervals))), rpe_unit),
        ("rpe_mean_interval", format_float(float(np.mean(rpe_result.intervals))), rpe_unit),
        ("rpe_max_interval", format_float(float(np.max(rpe_result.intervals))), rpe_unit),
        ("rpe_trans_rmse_m", format_float(rpe_trans.rmse), "m"),
        ("rpe_trans_mean_m", format_float(rpe_trans.mean), "m"),
        ("rpe_trans_median_m", format_float(rpe_trans.median), "m"),
        ("rpe_trans_std_m", format_float(rpe_trans.std), "m"),
        ("rpe_trans_min_m", format_float(rpe_trans.min_val), "m"),
        ("rpe_trans_max_m", format_float(rpe_trans.max_val), "m"),
        ("rpe_rot_rmse_deg", format_float(rpe_rot_deg.rmse), "deg"),
        ("rpe_rot_mean_deg", format_float(rpe_rot_deg.mean), "deg"),
        ("rpe_rot_median_deg", format_float(rpe_rot_deg.median), "deg"),
        ("rpe_rot_std_deg", format_float(rpe_rot_deg.std), "deg"),
        ("rpe_rot_min_deg", format_float(rpe_rot_deg.min_val), "deg"),
        ("rpe_rot_max_deg", format_float(rpe_rot_deg.max_val), "deg"),
    ]


def write_metrics_csv(output_path: Path, rows: list[tuple[str, str, str]]) -> None:
    with output_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(["metric", "value", "unit"])
        writer.writerows(rows)


def set_equal_xy_limits(ax: Any, x_values: np.ndarray, y_values: np.ndarray) -> None:
    x_min = float(np.min(x_values))
    x_max = float(np.max(x_values))
    y_min = float(np.min(y_values))
    y_max = float(np.max(y_values))
    x_mid = 0.5 * (x_min + x_max)
    y_mid = 0.5 * (y_min + y_max)
    span = max(x_max - x_min, y_max - y_min, 1e-3)
    half_extent = 0.5 * span * 1.12
    ax.set_xlim(x_mid - half_extent, x_mid + half_extent)
    ax.set_ylim(y_mid - half_extent, y_mid + half_extent)
    ax.set_aspect("equal", adjustable="box")


def save_trajectory_pdf(
    output_path: Path,
    run_id: str,
    align_mode: str,
    est_frame: str,
    ref_frame: str,
    ref_traj: Trajectory,
    est_traj: Trajectory,
    ate_trans_m: np.ndarray,
    ate_rmse_m: float,
    rpe_rmse_m: float,
    rpe_delta: float,
    rpe_unit: str,
) -> None:
    fig, (ax_xy, ax_err) = plt.subplots(
        1,
        2,
        figsize=(10.2, 4.6),
        gridspec_kw={"width_ratios": [1.25, 1.0]},
    )
    ax_xy.plot(
        ref_traj.positions[:, 0],
        ref_traj.positions[:, 1],
        color="#152532",
        linewidth=1.8,
        label="Ground truth",
    )
    ax_xy.plot(
        est_traj.positions[:, 0],
        est_traj.positions[:, 1],
        color="#ED8B2A",
        linewidth=1.4,
        linestyle="--",
        label=f"Estimated ({align_mode})",
    )
    ax_xy.scatter(
        [ref_traj.positions[0, 0]],
        [ref_traj.positions[0, 1]],
        color="#2E7D32",
        s=36,
        zorder=5,
        label="Start",
    )
    ax_xy.scatter(
        [ref_traj.positions[-1, 0]],
        [ref_traj.positions[-1, 1]],
        color="#C62828",
        marker="x",
        s=42,
        linewidths=1.8,
        zorder=5,
        label="End",
    )
    all_x = np.concatenate((ref_traj.positions[:, 0], est_traj.positions[:, 0]))
    all_y = np.concatenate((ref_traj.positions[:, 1], est_traj.positions[:, 1]))
    set_equal_xy_limits(ax_xy, all_x, all_y)
    ax_xy.set_xlabel("x (m)")
    ax_xy.set_ylabel("y (m)")
    ax_xy.set_title("Top-down trajectory (equal axes)")
    ax_xy.grid(True, color="#D0D5DD", linewidth=0.6)
    ax_xy.legend(loc="best", fontsize=8, frameon=True)

    elapsed_s = ref_traj.timestamps - ref_traj.timestamps[0]
    ax_err.plot(elapsed_s, ate_trans_m, color="#152532", linewidth=1.2, label="ATE translation")
    ax_err.axhline(
        ate_rmse_m,
        color="#ED8B2A",
        linestyle="--",
        linewidth=1.2,
        label=f"RMSE = {ate_rmse_m:.3f} m",
    )
    ax_err.set_xlabel("Elapsed time (s)")
    ax_err.set_ylabel("Translation error (m)")
    ax_err.set_title("ATE translation error over time")
    ax_err.set_ylim(bottom=0.0)
    ax_err.grid(True, color="#D0D5DD", linewidth=0.6)
    ax_err.legend(loc="best", fontsize=8, frameon=True)

    fig.suptitle(
        f"{run_id} | {est_frame} vs {ref_frame} | align={align_mode} | "
        f"ATE={ate_rmse_m:.3f} m | RPE({rpe_delta:g} {rpe_unit})={rpe_rmse_m:.3f} m",
        fontsize=10,
        fontweight="bold",
    )
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.94))
    fig.savefig(output_path, format="pdf")
    plt.close(fig)


def print_summary(rows: list[tuple[str, str, str]]) -> None:
    width = max(len(name) for name, _, _ in rows)
    for name, value, unit in rows:
        suffix = f" {unit}" if unit != "text" else ""
        print(f"{name:<{width}} : {value}{suffix}")


def evaluate(args: argparse.Namespace) -> None:
    validate_args(args)
    output_dir = args.output_dir if args.output_dir is not None else args.run_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    metadata = load_manifest_metadata(args.run_dir)
    run_id = metadata.get("run_id", args.run_dir.name)
    est_frame = args.est_frame or metadata.get("est_frame") or metadata.get("fixed_frame") or metadata.get("frame_id") or "estimated"
    ref_frame = args.ref_frame or metadata.get("ref_frame") or "ground_truth"

    est_raw = load_tum_trajectory(args.run_dir / "poses.tum")
    ref_raw = load_tum_trajectory(args.ground_truth)
    est_gaps = compute_gap_stats(est_raw.timestamps)
    ref_gaps = compute_gap_stats(ref_raw.timestamps)

    match = associate_timestamps(est_raw.timestamps, ref_raw.timestamps, args.tolerance)
    est_matched = slice_trajectory(est_raw, match.est_indices)
    ref_matched = slice_trajectory(ref_raw, match.ref_indices)
    matched_gaps = compute_gap_stats(ref_matched.timestamps)

    align_rotation, align_translation, backend_used = resolve_alignment(
        est_matched.positions,
        ref_matched.positions,
        args.align,
        args.backend,
    )
    est_aligned = apply_se3_transform(est_matched, align_rotation, align_translation)

    ate_trans_m, ate_rot_rad = compute_ate_errors(est_aligned, ref_matched)
    ate_trans_stats = summarize_errors(ate_trans_m)
    ate_rot_deg_stats = summarize_errors(np.degrees(ate_rot_rad))

    rpe_result = compute_rpe_errors(est_aligned, ref_matched, args.rpe_delta, args.rpe_unit, args.tolerance)
    rpe_trans_stats = summarize_errors(rpe_result.trans_errors_m)
    rpe_rot_deg_stats = summarize_errors(np.degrees(rpe_result.rot_errors_rad))

    est_length_m = compute_path_length(est_aligned.positions)
    ref_length_m = compute_path_length(ref_matched.positions)

    rows = build_metric_rows(
        run_id=run_id,
        est_frame=est_frame,
        ref_frame=ref_frame,
        align_mode=args.align,
        backend_used=backend_used,
        tolerance_s=args.tolerance,
        est_count=est_raw.raw_count,
        ref_count=ref_raw.raw_count,
        match=match,
        est_gaps=est_gaps,
        ref_gaps=ref_gaps,
        matched_gaps=matched_gaps,
        est_length_m=est_length_m,
        ref_length_m=ref_length_m,
        align_rotation=align_rotation,
        align_translation=align_translation,
        ate_trans=ate_trans_stats,
        ate_rot_deg=ate_rot_deg_stats,
        rpe_delta=args.rpe_delta,
        rpe_unit=args.rpe_unit,
        rpe_result=rpe_result,
        rpe_trans=rpe_trans_stats,
        rpe_rot_deg=rpe_rot_deg_stats,
    )

    metrics_path = output_dir / "metrics.csv"
    trajectory_path = output_dir / "trajectory.pdf"
    rows.extend(segment_rpe_rows(est_aligned, ref_matched))
    write_metrics_csv(metrics_path, rows)
    save_trajectory_pdf(
        output_path=trajectory_path,
        run_id=run_id,
        align_mode=args.align,
        est_frame=est_frame,
        ref_frame=ref_frame,
        ref_traj=ref_matched,
        est_traj=est_aligned,
        ate_trans_m=ate_trans_m,
        ate_rmse_m=ate_trans_stats.rmse,
        rpe_rmse_m=rpe_trans_stats.rmse,
        rpe_delta=args.rpe_delta,
        rpe_unit=args.rpe_unit,
    )
    print_summary(rows)
    print(f"saved metrics.csv: {metrics_path}")
    print(f"saved trajectory.pdf: {trajectory_path}")


def main(argv: list[str] | None = None) -> int:
    try:
        args = parse_args(argv)
        evaluate(args)
    except (FileNotFoundError, ValueError, ImportError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
