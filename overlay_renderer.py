"""
overlay_renderer.py — All visual rendering for Roboyaan Tracker.

Responsibilities
────────────────
• Animated targeting brackets (pulsing corner brackets + crosshair dot)
• Gradient motion trails
• Ghost silhouette for recently-lost targets
• Semi-transparent labels with confidence + track duration
• Left info panel (FPS, targets, tracks, voice, hotkeys)
• Bottom text-input bar with blinking cursor + live class suggestions
• Floating alert toasts (fade out after 3 s)
• Heatmap overlay toggle
• Mini-map quadrant indicator
• "New target locked!" flash effect
"""

import math
import time
from typing import Dict, List, Optional, Set, Tuple

import cv2
import numpy as np

from config import Config
from tracker import GhostRecord, TrackInfo


# ── Helpers ────────────────────────────────────────────────────────────────────

def _blend_rect(
    frame: cv2.Mat,
    pt1: Tuple[int, int],
    pt2: Tuple[int, int],
    color: Tuple[int, int, int],
    alpha: float,
) -> None:
    """Draw a filled semi-transparent rectangle on ``frame`` in-place."""
    overlay = frame.copy()
    cv2.rectangle(overlay, pt1, pt2, color, cv2.FILLED)
    cv2.addWeighted(overlay, alpha, frame, 1.0 - alpha, 0, frame)


def _put_text(
    frame: cv2.Mat,
    text: str,
    org: Tuple[int, int],
    scale: float = 0.52,
    color: Tuple[int, int, int] = Config.TEXT_COLOR,
    thickness: int = 1,
    font: int = cv2.FONT_HERSHEY_DUPLEX,
) -> int:
    """Draw anti-aliased text; returns the text width in pixels."""
    (w, _), _ = cv2.getTextSize(text, font, scale, thickness)
    cv2.putText(frame, text, org, font, scale, color, thickness, cv2.LINE_AA)
    return w


# ── Main renderer ──────────────────────────────────────────────────────────────

class OverlayRenderer:
    """Stateful overlay renderer — create one instance and call its methods each frame."""

    def __init__(self) -> None:
        self._start_time   = time.time()
        self._color_map:   Dict[str, Tuple[int, int, int]] = {}
        self._color_idx:   int = 0

        # Alert toasts:  (message, timestamp, color)
        self._alerts: List[Tuple[str, float, Tuple[int, int, int]]] = []

        # "New lock" flash effect: track_id → timestamp
        self._new_lock_ts: Dict[int, float] = {}

        # Heatmap accumulator (lazy-init on first frame)
        self._heatmap: Optional[np.ndarray] = None

    # ── Color map ──────────────────────────────────────────────────────────────

    def color_for(self, cls: str) -> Tuple[int, int, int]:
        if cls not in self._color_map:
            self._color_map[cls] = Config.CLASS_COLORS[
                self._color_idx % len(Config.CLASS_COLORS)
            ]
            self._color_idx += 1
        return self._color_map[cls]

    # ── Alert API ──────────────────────────────────────────────────────────────

    def add_alert(
        self,
        msg: str,
        color: Tuple[int, int, int] = Config.SUCCESS_COLOR,
    ) -> None:
        self._alerts.append((msg, time.time(), color))

    # ── Heatmap ────────────────────────────────────────────────────────────────

    def update_heatmap(self, frame: cv2.Mat, tracks: List[TrackInfo]) -> None:
        h, w = frame.shape[:2]
        if self._heatmap is None or self._heatmap.shape != (h, w):
            self._heatmap = np.zeros((h, w), dtype=np.float32)
        self._heatmap *= 0.97  # temporal decay
        for t in tracks:
            cx = int((t.bbox[0] + t.bbox[2]) / 2)
            cy = int((t.bbox[1] + t.bbox[3]) / 2)
            cv2.circle(self._heatmap, (cx, cy), 50, 20.0, cv2.FILLED)

    def draw_heatmap(self, frame: cv2.Mat) -> None:
        if self._heatmap is None:
            return
        h, w = frame.shape[:2]
        hm = cv2.normalize(self._heatmap, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
        hm_col = cv2.applyColorMap(hm, cv2.COLORMAP_TURBO)
        roi = frame[:, Config.PANEL_WIDTH:]
        blended = cv2.addWeighted(roi, 0.65, hm_col[:, Config.PANEL_WIDTH:], 0.35, 0)
        frame[:, Config.PANEL_WIDTH:] = blended

    # ── Per-track rendering ────────────────────────────────────────────────────

    def draw_trail(
        self,
        frame: cv2.Mat,
        trail: List[Tuple[int, int]],
        color: Tuple[int, int, int],
    ) -> None:
        if len(trail) < Config.TRAIL_MIN_DISPLAY:
            return
        for i in range(1, len(trail)):
            frac = i / len(trail)
            c = tuple(int(v * frac) for v in color)
            cv2.line(frame, trail[i - 1], trail[i], c, max(1, int(3 * frac)), cv2.LINE_AA)

    def draw_animated_brackets(
        self,
        frame: cv2.Mat,
        x1: int, y1: int, x2: int, y2: int,
        color: Tuple[int, int, int],
        track_id: int,
    ) -> None:
        """Pulsing corner-bracket targeting reticle."""
        t     = time.time()
        pulse = 0.65 + 0.35 * math.sin(t * 5.0 + int(track_id) * 1.3)
        c     = tuple(int(v * pulse) for v in color)

        bw = max(12, int((x2 - x1) * 0.22))
        bh = max(12, int((y2 - y1) * 0.22))
        th = 2

        corners = [
            ((x1, y1), (x1 + bw, y1), (x1, y1 + bh)),
            ((x2, y1), (x2 - bw, y1), (x2, y1 + bh)),
            ((x1, y2), (x1 + bw, y2), (x1, y2 - bh)),
            ((x2, y2), (x2 - bw, y2), (x2, y2 - bh)),
        ]
        for apex, h_end, v_end in corners:
            cv2.line(frame, apex, h_end, c, th, cv2.LINE_AA)
            cv2.line(frame, apex, v_end, c, th, cv2.LINE_AA)

        # Crosshair centre dot (pulses in radius)
        cx, cy = (x1 + x2) // 2, (y1 + y2) // 2
        r = max(3, int(5 * pulse))
        cv2.circle(frame, (cx, cy), r, c, cv2.FILLED, cv2.LINE_AA)
        cv2.circle(frame, (cx, cy), r + 2, c, 1, cv2.LINE_AA)

    def draw_label(
        self,
        frame: cv2.Mat,
        x1: int, y1: int,
        text: str,
        color: Tuple[int, int, int],
    ) -> None:
        font, scale, thick = cv2.FONT_HERSHEY_DUPLEX, 0.52, 1
        (tw, th), bl = cv2.getTextSize(text, font, scale, thick)
        pad = 4
        by1, by2 = y1 - th - pad * 2 - bl, y1
        bx2 = x1 + tw + pad * 2
        _blend_rect(frame, (x1, by1), (bx2, by2), color, 0.70)
        cv2.putText(frame, text, (x1 + pad, y1 - pad - bl),
                    font, scale, (255, 255, 255), thick, cv2.LINE_AA)

    def draw_ghost(
        self,
        frame: cv2.Mat,
        ghost: GhostRecord,
    ) -> None:
        """Translucent dashed-outline ghost at last known position."""
        alpha = max(0.0, 1.0 - ghost.age / Config.GHOST_DISPLAY_SECONDS)
        if alpha < 0.05:
            return
        color = self.color_for(ghost.cls)
        x1, y1, x2, y2 = (int(v) for v in ghost.bbox)
        c = tuple(int(v * alpha * 0.6) for v in color)
        # Dashed rectangle simulation via 4 line segments
        for (p1, p2) in [((x1, y1), (x2, y1)), ((x2, y1), (x2, y2)),
                         ((x2, y2), (x1, y2)), ((x1, y2), (x1, y1))]:
            _draw_dashed_line(frame, p1, p2, c, 2, 10)
        cx, cy = (x1 + x2) // 2, (y1 + y2) // 2
        label = f"[LOST] {ghost.cls}  ({Config.GHOST_DISPLAY_SECONDS - ghost.age:.1f}s)"
        _put_text(frame, label, (x1, y1 - 6), color=c)

    def draw_new_lock_flash(
        self,
        frame: cv2.Mat,
        track: TrackInfo,
    ) -> None:
        """Green flash vignette on the first frame a new track is confirmed."""
        if track.is_new:
            self._new_lock_ts[track.id] = time.time()

        ts = self._new_lock_ts.get(track.id)
        if ts is None:
            return
        age = time.time() - ts
        if age > 0.6:
            self._new_lock_ts.pop(track.id, None)
            return

        alpha = max(0.0, 0.4 * (1.0 - age / 0.6))
        x1, y1, x2, y2 = (int(v) for v in track.bbox)
        _blend_rect(frame, (x1, y1), (x2, y2), (0, 255, 128), alpha)

    # ── Info panel ─────────────────────────────────────────────────────────────

    def draw_info_panel(
        self,
        frame: cv2.Mat,
        fps: float,
        inference_ms: float,
        targets: Set[str],
        tracks: List[TrackInfo],
        voice_status: str,
        last_heard: str,
        show_heatmap: bool,
        conf_threshold: float,
        available_classes: List[str],
        detected_classes: List[str],
    ) -> None:
        h, w = frame.shape[:2]
        pw = Config.PANEL_WIDTH

        # Panel background
        _blend_rect(frame, (0, 0), (pw, h), (8, 8, 20), Config.PANEL_ALPHA)
        cv2.line(frame, (pw, 0), (pw, h), (50, 50, 80), 1)

        y, dy = 20, 0

        def section(label: str) -> None:
            nonlocal y
            y += 8
            cv2.line(frame, (6, y), (pw - 6, y), (40, 40, 65), 1)
            y += 14
            _put_text(frame, label, (8, y), scale=0.48,
                      color=Config.ACCENT_COLOR, font=cv2.FONT_HERSHEY_DUPLEX)
            y += 18

        def row(label: str, val: str, val_color=Config.TEXT_COLOR) -> None:
            nonlocal y
            _put_text(frame, label, (10, y), scale=0.42, color=Config.DIM_COLOR)
            _put_text(frame, val, (pw // 2, y), scale=0.42, color=val_color)
            y += 17

        # ── Title ──
        _put_text(frame, "ROBOYAAN", (8, y), scale=0.58,
                  color=Config.ACCENT_COLOR, thickness=1, font=cv2.FONT_HERSHEY_DUPLEX)
        y += 16
        _put_text(frame, "TARGET TRACKER", (8, y), scale=0.40, color=Config.DIM_COLOR)
        y += 6

        elapsed = time.time() - self._start_time
        uptime  = f"{int(elapsed//3600):02d}:{int((elapsed%3600)//60):02d}:{int(elapsed%60):02d}"

        # ── Performance ──
        section("PERFORMANCE")
        fps_c = Config.SUCCESS_COLOR if fps >= 20 else Config.WARN_COLOR if fps >= 12 else Config.DANGER_COLOR
        row("FPS",      f"{fps:5.1f}", fps_c)
        row("Latency",  f"{inference_ms:5.1f} ms")
        row("Uptime",   uptime)
        row("Confidence", f"{conf_threshold:.0%}")
        row("Heatmap",  "ON" if show_heatmap else "off",
            Config.SUCCESS_COLOR if show_heatmap else Config.DIM_COLOR)

        # ── Targets ──
        section("TARGETS")
        if targets:
            for cls in sorted(targets):
                color = self.color_for(cls)
                cv2.rectangle(frame, (10, y - 11), (20, y - 1), color, cv2.FILLED)
                _put_text(frame, cls, (26, y - 1), scale=0.45)
                y += 16
        else:
            _put_text(frame, "  Tracking ALL objects", (8, y), scale=0.42, color=Config.SUCCESS_COLOR)
            y += 16
            _put_text(frame, "  (type below to filter)", (8, y), scale=0.38, color=Config.DIM_COLOR)
            y += 14

        # ── Live Detections (suggestions) ──
        section("DETECTED NOW")
        if detected_classes:
            visible = [c for c in detected_classes if c not in targets][:5]
            for cls in visible:
                color = self.color_for(cls)
                cv2.circle(frame, (14, y - 5), 4, color, cv2.FILLED, cv2.LINE_AA)
                _put_text(frame, cls, (24, y - 1), scale=0.42, color=Config.DIM_COLOR)
                y += 15
        else:
            _put_text(frame, "  Nothing detected", (8, y), scale=0.42, color=Config.DIM_COLOR)
            y += 15

        # ── Active tracks ──
        section(f"TRACKING  ({len(tracks)})")
        for t in tracks[:7]:
            color = self.color_for(t.cls)
            icon_x = 14
            cv2.circle(frame, (icon_x, y - 5), 4, color, cv2.FILLED, cv2.LINE_AA)
            label = f"#{t.id} {t.cls}  {int(t.conf*100)}%  {t.duration:.0f}s"
            _put_text(frame, label, (24, y - 1), scale=0.40, color=color)
            y += 15

        # ── Voice ──
        section("VOICE")
        _put_text(frame, voice_status[:30], (10, y), scale=0.40, color=Config.TEXT_COLOR)
        y += 15
        if last_heard:
            _put_text(frame, last_heard[:28], (10, y), scale=0.40, color=Config.SUCCESS_COLOR)
            y += 15

        # ── Hotkeys ──
        section("HOTKEYS")
        keys = [
            ("[Q/ESC]", "Quit"),
            ("[C]",     "Clear targets"),
            ("[R]",     "Reset tracker"),
            ("[H]",     "Heatmap"),
            ("[S]",     "Screenshot"),
            ("[+/-]",   "Confidence"),
            ("[ENTER]", "Add target"),
        ]
        for k, v in keys:
            _put_text(frame, k, (10, y),      scale=0.37, color=Config.ACCENT_COLOR)
            _put_text(frame, v, (pw//2 - 5, y), scale=0.37, color=Config.DIM_COLOR)
            y += 14

    # ── Input bar ──────────────────────────────────────────────────────────────

    def draw_input_bar(
        self,
        frame: cv2.Mat,
        input_text: str,
        suggestions: List[str],
    ) -> None:
        h, w = frame.shape[:2]
        bar_h = Config.INPUT_BAR_H
        pw    = Config.PANEL_WIDTH

        _blend_rect(frame, (0, h - bar_h), (w, h), (10, 10, 25), 0.88)
        cv2.line(frame, (0, h - bar_h), (w, h - bar_h), Config.ACCENT_COLOR, 1)

        blink = (time.time() % 1.0) < 0.55
        cursor = "_" if blink else " "

        # Prompt label
        _put_text(frame, "Filter target:", (pw + 12, h - 14),
                  scale=0.52, color=Config.ACCENT_COLOR)

        # Input box background
        box_x1, box_y1 = pw + 130, h - bar_h + 6
        box_x2, box_y2 = pw + 480, h - 6
        _blend_rect(frame, (box_x1, box_y1), (box_x2, box_y2), (30, 30, 50), 0.85)
        cv2.rectangle(frame, (box_x1, box_y1), (box_x2, box_y2), Config.ACCENT_COLOR, 1)

        display = (input_text if input_text else "type class name & press ENTER...")
        txt_color = (255, 255, 255) if input_text else Config.DIM_COLOR
        _put_text(frame, display + cursor, (box_x1 + 6, h - 12),
                  scale=0.52, color=txt_color)

        # Autocomplete suggestions
        if suggestions and input_text:
            sx = pw + 130
            sy = h - bar_h - 8
            for i, s in enumerate(suggestions[:5]):
                bx = sx + i * 110
                _blend_rect(frame, (bx - 2, sy - 14), (bx + 100, sy + 2), (30, 30, 50), 0.85)
                _put_text(frame, s, (bx, sy), scale=0.42, color=Config.DIM_COLOR)

        # Right hint
        hint = "ENTER=add  BACKSPACE=del  comma=multi  voice=hands-free"
        (hw, _), _ = cv2.getTextSize(hint, cv2.FONT_HERSHEY_SIMPLEX, 0.35, 1)
        cv2.putText(frame, hint, (w - hw - 8, h - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.35, Config.DIM_COLOR, 1, cv2.LINE_AA)

    # ── Alert toasts ───────────────────────────────────────────────────────────

    def draw_alerts(self, frame: cv2.Mat) -> None:
        now = time.time()
        self._alerts = [(m, ts, c) for m, ts, c in self._alerts if now - ts < 3.5]
        h   = frame.shape[0]
        pw  = Config.PANEL_WIDTH

        for i, (msg, ts, color) in enumerate(reversed(self._alerts)):
            age   = now - ts
            alpha = min(1.0, (3.5 - age) / 0.4)
            y     = h - Config.INPUT_BAR_H - 30 - i * 32
            x     = pw + 18

            (tw, th), _ = cv2.getTextSize(msg, cv2.FONT_HERSHEY_DUPLEX, 0.55, 1)
            _blend_rect(frame, (x - 6, y - th - 6), (x + tw + 6, y + 4),
                        (18, 18, 35), 0.80 * alpha)
            c = tuple(int(v * alpha) for v in color)
            cv2.putText(frame, msg, (x, y),
                        cv2.FONT_HERSHEY_DUPLEX, 0.55, c, 1, cv2.LINE_AA)

    # ── Empty-state overlay ────────────────────────────────────────────────────

    def draw_no_target_overlay(self, frame: cv2.Mat) -> None:
        h, w = frame.shape[:2]
        pw   = Config.PANEL_WIDTH
        msg1 = "No targets set"
        msg2 = "Type a class name below  ·  or say it out loud"
        cx   = pw + (w - pw) // 2
        cy   = h // 2

        (w1, h1), _ = cv2.getTextSize(msg1, cv2.FONT_HERSHEY_DUPLEX, 0.7, 1)
        (w2, h2), _ = cv2.getTextSize(msg2, cv2.FONT_HERSHEY_SIMPLEX, 0.45, 1)

        cv2.putText(frame, msg1, (cx - w1 // 2, cy),
                    cv2.FONT_HERSHEY_DUPLEX, 0.7, (70, 70, 100), 1, cv2.LINE_AA)
        cv2.putText(frame, msg2, (cx - w2 // 2, cy + 28),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (55, 55, 80), 1, cv2.LINE_AA)

    # ── Quadrant mini-map ──────────────────────────────────────────────────────

    def draw_minimap(self, frame: cv2.Mat, tracks: List[TrackInfo]) -> None:
        """Top-right mini-map showing where each tracked object is in the frame."""
        if not tracks:
            return
        h, w    = frame.shape[:2]
        pw      = Config.PANEL_WIDTH
        mm_w, mm_h = 80, 55
        mm_x = w - mm_w - 6
        mm_y = 6

        _blend_rect(frame, (mm_x, mm_y), (mm_x + mm_w, mm_y + mm_h), (15, 15, 30), 0.82)
        cv2.rectangle(frame, (mm_x, mm_y), (mm_x + mm_w, mm_y + mm_h),
                      Config.ACCENT_COLOR, 1)
        _put_text(frame, "MAP", (mm_x + 3, mm_y + 10), scale=0.30, color=Config.DIM_COLOR)

        fw = w - pw
        fh = h - Config.INPUT_BAR_H

        for t in tracks:
            cx = int((t.bbox[0] + t.bbox[2]) / 2)
            cy = int((t.bbox[1] + t.bbox[3]) / 2)
            rx = (cx - pw) / max(1, fw)
            ry = cy / max(1, fh)
            dx = mm_x + int(rx * mm_w)
            dy = mm_y + int(ry * mm_h)
            dx = max(mm_x + 3, min(mm_x + mm_w - 3, dx))
            dy = max(mm_y + 3, min(mm_y + mm_h - 3, dy))
            color = self.color_for(t.cls)
            cv2.circle(frame, (dx, dy), 4, color, cv2.FILLED, cv2.LINE_AA)


# ── Utility ────────────────────────────────────────────────────────────────────

def _draw_dashed_line(
    img: cv2.Mat,
    pt1: Tuple[int, int],
    pt2: Tuple[int, int],
    color: Tuple[int, int, int],
    thickness: int = 1,
    gap: int = 10,
) -> None:
    x1, y1 = pt1
    x2, y2 = pt2
    dist  = math.hypot(x2 - x1, y2 - y1)
    steps = int(dist / gap)
    if steps == 0:
        cv2.line(img, pt1, pt2, color, thickness, cv2.LINE_AA)
        return
    for i in range(steps):
        t0 = i / steps
        t1 = min(1.0, (i + 0.5) / steps)
        p0 = (int(x1 + t0 * (x2 - x1)), int(y1 + t0 * (y2 - y1)))
        p1 = (int(x1 + t1 * (x2 - x1)), int(y1 + t1 * (y2 - y1)))
        cv2.line(img, p0, p1, color, thickness, cv2.LINE_AA)
