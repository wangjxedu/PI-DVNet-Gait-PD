"""
video_io.py — Unique-frame timestamp extraction for dual-view PD gait videos.

Solves the multi-wave container refresh-rate heterogeneity:
  - ~9.5 fps held-frame streams (e.g., HC & ALL_DATA): exact sensor-refresh frames
    are kept with their true physical timestamps t_k = frame_idx / nominal_fps.
  - True 30 fps continuous streams (e.g., 20250523): uniformly subsampled at
    `target_fps` (default 10.0 Hz, i.e., every 3rd frame) with zero jitter.
  - Also computes exact per-video effective capture FPS for audit/QC.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Generator, Optional, Tuple

import cv2
import numpy as np


@dataclass
class VideoReadStats:
    video_path: str
    width: int
    height: int
    nominal_fps: float
    n_raw_frames: int
    n_unique_sensor_frames: int
    n_emitted_frames: int
    duration_sec: float
    effective_fps: float
    stream_regime: str  # "held_10fps" | "true_30fps" | "other"


def _make_thumb(frame_bgr: np.ndarray, size: Tuple[int, int] = (160, 90)) -> np.ndarray:
    gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
    return cv2.resize(gray, size, interpolation=cv2.INTER_AREA).astype(np.int16)


def iter_unique_frames(
    video_path: str | Path,
    target_fps: float = 10.0,
    diff_p99_thr: float = 2.0,
    heartbeat_frames: int = 6,
    keep_all_unique: bool = False,
    max_raw_frames: Optional[int] = None,
) -> Generator[Tuple[int, float, np.ndarray], None, VideoReadStats]:
    """
    Stream-decode a video and yield `(frame_idx, timestamp_sec, frame_bgr)` for
    each genuinely refreshed frame at ~`target_fps` (or every unique frame if
    `keep_all_unique=True`).

    One-pass adaptive rule:
      - Frame 0 is always yielded.
      - For frame `idx > 0`, compute `p99_diff = percentile(|thumb[idx] - thumb[idx-1]|, 99)`
        on a 160x90 grayscale thumbnail (robust even when the patient occupies <3% of pixels
        at the far end of a static corridor: held H.264 duplicates have p99 <= 1, while
        genuine sensor refreshes have p99 >= 2).
      - `is_sensor_refresh = (p99_diff >= diff_p99_thr)`.
      - If `keep_all_unique`: yield whenever `is_sensor_refresh` or heartbeat reached.
      - Otherwise (default `target_fps=10.0`, `min_step=round(nominal_fps/target_fps)=3`):
          * On true-30fps streams (`prev_was_dup == False`): yield strictly every `min_step` frames.
          * On held ~9.5fps streams (`prev_was_dup == True`): yield on exact `is_sensor_refresh`
            whenever `idx - last_kept_idx >= max(2, min_step - 1)` so `[3, 3, 2, 4]` gaps are
            captured at their exact physical refresh timestamp with 0 ms bias!
          * Heartbeat safeguard: if subject stands still for `>= heartbeat_frames`, yield anyway.

    Returns `VideoReadStats` via StopIteration.value (or use `read_unique_frames_with_stats`).
    """
    path_str = str(video_path)
    cap = cv2.VideoCapture(path_str)
    if not cap.isOpened():
        raise RuntimeError(f"Failed to open video: {path_str}")

    nominal_fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
    if nominal_fps <= 1.0 or nominal_fps > 240.0:
        nominal_fps = 30.0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
    min_step = max(1, int(round(nominal_fps / max(target_fps, 1.0))))
    held_min_step = max(2, min_step - 1)

    n_raw = 0
    n_unique = 0
    n_emitted = 0
    prev_thumb: Optional[np.ndarray] = None
    last_kept_idx = -999
    prev_was_dup = False

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            idx = n_raw
            n_raw += 1
            if max_raw_frames is not None and idx >= max_raw_frames:
                break

            thumb = _make_thumb(frame)
            if idx == 0:
                n_unique = 1
                n_emitted = 1
                last_kept_idx = 0
                prev_thumb = thumb
                prev_was_dup = False
                yield (0, 0.0, frame)
                continue

            # Equivalent to p99(|diff|) >= diff_p99_thr without sorting (30x faster)
            changed_px = int(np.count_nonzero(np.abs(thumb - prev_thumb) >= diff_p99_thr))
            is_refresh = changed_px >= (thumb.size // 100)
            if is_refresh:
                n_unique += 1

            gap = idx - last_kept_idx
            should_emit = False
            if keep_all_unique:
                if is_refresh or gap >= heartbeat_frames:
                    should_emit = True
            else:
                if is_refresh:
                    if gap >= min_step:
                        should_emit = True
                    elif prev_was_dup and gap >= held_min_step:
                        # Exact sensor refresh after held duplicate(s) -> zero timestamp bias
                        should_emit = True
                elif gap >= heartbeat_frames:
                    # Stationary standing pause heartbeat
                    should_emit = True

            if should_emit:
                n_emitted += 1
                last_kept_idx = idx
                yield (idx, idx / nominal_fps, frame)

            prev_was_dup = not is_refresh
            prev_thumb = thumb
    finally:
        cap.release()

    duration_sec = n_raw / nominal_fps if n_raw > 0 else 0.0
    effective_fps = n_unique / duration_sec if duration_sec > 0 else 0.0
    if effective_fps >= 20.0:
        regime = "true_30fps"
    elif 5.0 <= effective_fps <= 14.0:
        regime = "held_10fps"
    else:
        regime = "other"

    return VideoReadStats(
        video_path=path_str,
        width=width,
        height=height,
        nominal_fps=round(nominal_fps, 4),
        n_raw_frames=n_raw,
        n_unique_sensor_frames=n_unique,
        n_emitted_frames=n_emitted,
        duration_sec=round(duration_sec, 4),
        effective_fps=round(effective_fps, 3),
        stream_regime=regime,
    )
