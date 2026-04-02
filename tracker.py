"""
tracker.py — DeepSORT multi-object tracker with:
  • EMA (Exponential Moving Average) bounding-box smoothing to kill flicker
  • Per-track motion-trail history
  • Ghost silhouette display when a target is temporarily lost
  • Automatic re-identification via DeepSORT's appearance embeddings

DeepSORT parameter tuning guide is in README.md.
"""

import collections
import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Set, Tuple

import cv2
import numpy as np
from deep_sort_realtime.deepsort_tracker import DeepSort

from config import Config


@dataclass
class TrackInfo:
    """All data associated with one confirmed track."""
    id: int
    cls: str
    bbox: List[float]          # [x1, y1, x2, y2] — smoothed
    conf: float
    trail: List[Tuple[int, int]]
    duration: float            # seconds since first seen
    is_new: bool = False       # True for the very first confirmed frame


@dataclass
class GhostRecord:
    """Last known position of a lost target, shown as a ghost silhouette."""
    cls: str
    bbox: List[float]
    lost_at: float = field(default_factory=time.time)

    @property
    def age(self) -> float:
        return time.time() - self.lost_at

    @property
    def is_expired(self) -> bool:
        return self.age > Config.GHOST_DISPLAY_SECONDS


class _BBoxSmoother:
    """
    Per-track Exponential Moving Average smoother.

    New bbox  →  smoothed = α * new + (1−α) * prev
    A higher α tracks the detection more closely (less smoothing).
    A lower  α smooths more aggressively (more lag but zero jitter).
    """

    def __init__(self, alpha: float = Config.SMOOTHING_ALPHA):
        self._alpha = alpha
        self._state: Dict[int, List[float]] = {}

    def smooth(self, track_id: int, bbox: List[float]) -> List[float]:
        if track_id not in self._state:
            self._state[track_id] = list(bbox)
        else:
            a, prev = self._alpha, self._state[track_id]
            self._state[track_id] = [a * n + (1 - a) * p for n, p in zip(bbox, prev)]
        return list(self._state[track_id])

    def remove(self, track_id: int) -> None:
        self._state.pop(track_id, None)

    def reset(self) -> None:
        self._state.clear()


class Tracker:
    """
    Main tracking manager.

    Call ``update(detections, frame, target_classes)`` every frame.
    It returns a list of ``TrackInfo`` objects — one per confirmed,
    target-class track — plus a list of ``GhostRecord`` objects for
    recently-lost targets.
    """

    def __init__(self) -> None:
        self._deepsort = self._make_deepsort()
        self._smoother = _BBoxSmoother()

        # trail:   track_id → deque of (cx, cy) centre points
        self._trails:      Dict[int, collections.deque] = {}
        # cls map: track_id → class name (persists across detection gaps)
        self._track_cls:   Dict[int, str]               = {}
        # first-seen timestamp per track
        self._first_seen:  Dict[int, float]             = {}
        # ghost records for recently-lost target classes
        self._ghosts:      Dict[str, GhostRecord]       = {}
        # currently active IDs (for ghost-detection diff)
        self._active_ids:  Set[int]                     = set()
        # IDs confirmed in the previous frame
        self._prev_ids:    Set[int]                     = set()

    # ── Public API ─────────────────────────────────────────────────────────────

    def update(
        self,
        detections: list,
        frame: cv2.Mat,
        target_classes: Set[str],
    ) -> Tuple[List[TrackInfo], List[GhostRecord]]:
        """
        Run one update cycle.

        Parameters
        ----------
        detections : list of ([x,y,w,h], conf, cls_name)
            Raw detections from ObjectDetector (all classes).
        frame : BGR image
            Current frame (used by DeepSORT's embedder).
        target_classes : set of str
            Class names the user wants to track. Empty = nothing.

        Returns
        -------
        tracks : list[TrackInfo]
        ghosts : list[GhostRecord]  — expired ghosts are excluded
        """
        # ── Filter to target classes only (empty = track everything) ──
        filtered = (
            [d for d in detections if d[2] in target_classes]
            if target_classes else detections
        )

        # ── DeepSORT update ──
        raw_tracks = self._deepsort.update_tracks(filtered, frame=frame)

        tracks:       List[TrackInfo]   = []
        current_ids:  Set[int]          = set()

        for t in raw_tracks:
            if not t.is_confirmed():
                continue

            tid  = int(t.track_id)
            ltrb = list(t.to_ltrb())

            # Class name — prefer live detection, fall back to memory
            cls = (t.get_det_class() or self._track_cls.get(tid, "unknown")).lower()
            self._track_cls[tid] = cls

            # Only surface tracks whose class is still targeted
            if target_classes and cls not in target_classes:
                continue

            conf = float(t.det_conf) if t.det_conf is not None else 0.0

            # EMA smoothing
            smooth_bbox = self._smoother.smooth(tid, ltrb)

            # Trail
            cx = int((smooth_bbox[0] + smooth_bbox[2]) / 2)
            cy = int((smooth_bbox[1] + smooth_bbox[3]) / 2)
            if tid not in self._trails:
                self._trails[tid]     = collections.deque(maxlen=Config.TRAIL_MAX_LENGTH)
                self._first_seen[tid] = time.time()
            self._trails[tid].append((cx, cy))

            current_ids.add(tid)

            # Remove ghost for this class if we're actively tracking it
            self._ghosts.pop(cls, None)

            is_new = tid not in self._prev_ids

            tracks.append(TrackInfo(
                id       = tid,
                cls      = cls,
                bbox     = smooth_bbox,
                conf     = conf,
                trail    = list(self._trails[tid]),
                duration = time.time() - self._first_seen.get(tid, time.time()),
                is_new   = is_new,
            ))

        # ── Detect lost tracks → create ghosts ──
        lost_ids = self._active_ids - current_ids
        for tid in lost_ids:
            cls = self._track_cls.get(tid)
            if cls and cls in target_classes:
                # Only store ghost if we have a last-known bbox
                last_bbox = self._smoother._state.get(tid)
                if last_bbox:
                    self._ghosts[cls] = GhostRecord(cls=cls, bbox=list(last_bbox))
            # Clean up smoother & trail for confirmed-lost IDs
            self._smoother.remove(tid)
            self._trails.pop(tid, None)

        self._prev_ids  = current_ids.copy()
        self._active_ids = current_ids

        # Expire old ghosts
        self._ghosts = {k: v for k, v in self._ghosts.items() if not v.is_expired}

        ghosts = [g for g in self._ghosts.values() if not g.is_expired]
        return tracks, ghosts

    def reset(self) -> None:
        """Completely reset tracker state (new DeepSORT instance)."""
        self._deepsort = self._make_deepsort()
        self._smoother.reset()
        self._trails.clear()
        self._track_cls.clear()
        self._first_seen.clear()
        self._ghosts.clear()
        self._active_ids.clear()
        self._prev_ids.clear()

    # ── Internal ───────────────────────────────────────────────────────────────

    @staticmethod
    def _make_deepsort() -> DeepSort:
        return DeepSort(
            max_age=Config.DEEPSORT_MAX_AGE,
            n_init=Config.DEEPSORT_N_INIT,
            max_cosine_distance=Config.DEEPSORT_MAX_COSINE_DISTANCE,
            nn_budget=Config.DEEPSORT_NN_BUDGET,
            embedder=Config.DEEPSORT_EMBEDDER,
            half=False,
            bgr=True,
        )
