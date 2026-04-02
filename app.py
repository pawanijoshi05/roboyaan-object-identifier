"""
app.py — TrackingApp: the top-level orchestrator for Roboyaan Tracker.

Wires together:
  VideoHandler  →  ObjectDetector  →  Tracker  →  OverlayRenderer
  VoiceController (side-channel, updates self.targets asynchronously)

Keyboard Shortcuts
──────────────────
  ENTER           add typed class name(s) as targets (comma-separated)
  BACKSPACE       delete last typed character
  Q / ESC         quit
  C               clear all targets + reset tracker
  R               reset tracker (keep targets)
  H               toggle heatmap overlay
  S               save screenshot to disk
  + / =           raise YOLO confidence threshold by 5 %
  -               lower YOLO confidence threshold by 5 %
"""

import time
from pathlib import Path
from typing import List, Set

import cv2

from config import Config
from detector import ObjectDetector
from overlay_renderer import OverlayRenderer
from tracker import Tracker
from video_handler import VideoHandler
from voice_controller import VoiceController


class TrackingApp:
    """Main application class — call ``.run()`` to start the event loop."""

    def __init__(self) -> None:
        print("\n" + "═" * 55)
        print("   ROBOYAAN  —  Target-Specific Tracking System")
        print("═" * 55)

        print("[1/4] Opening camera …")
        self.video    = VideoHandler()

        print("[2/4] Loading YOLO model …")
        self.detector = ObjectDetector()

        print("[3/4] Initialising tracker …")
        self.tracker  = Tracker()

        print("[4/4] Setting up voice controller …")
        self.renderer = OverlayRenderer()
        self.voice    = VoiceController(self._handle_voice_command)

        # ── State ──────────────────────────────────────────────────────────────
        self.targets:      Set[str]  = set()
        self.input_text:   str       = ""
        self.show_heatmap: bool      = False
        self.running:      bool      = False

        # ── FPS tracking ───────────────────────────────────────────────────────
        self._fps:         float     = 0.0
        self._frame_cnt:   int       = 0
        self._fps_ts:      float     = time.perf_counter()

        # last rendered frame (for screenshot)
        self._last_frame:  cv2.Mat | None = None

        # suggestions derived from latest detection
        self._suggestions: List[str] = []
        self._detected_cls: List[str] = []

        print("\n✔ Ready!  Press Q to quit.\n")

    # ── Voice command handler (called from voice thread) ───────────────────────

    def _handle_voice_command(self, command: str, arg: str | None) -> None:
        if command == "add" and arg:
            for cls in [c.strip().lower() for c in arg.split(",")]:
                if cls:
                    self.targets.add(cls)
            self.renderer.add_alert(f"🎙 Added: {arg}", Config.SUCCESS_COLOR)

        elif command == "remove" and arg:
            self.targets.discard(arg.lower())
            self.renderer.add_alert(f"🎙 Removed: {arg}", Config.WARN_COLOR)

        elif command == "clear":
            self.targets.clear()
            self.tracker.reset()
            self.renderer.add_alert("🎙 Cleared all targets", Config.WARN_COLOR)

        elif command == "reset":
            self.tracker.reset()
            self.renderer.add_alert("🎙 Tracker reset", Config.ACCENT_COLOR)

        elif command == "confidence" and arg:
            try:
                val = int(arg) / 100.0
                Config.CONFIDENCE_THRESHOLD = max(0.10, min(0.95, val))
                self.renderer.add_alert(f"🎙 Confidence → {arg}%", Config.ACCENT_COLOR)
            except ValueError:
                pass

    # ── Keyboard handler ───────────────────────────────────────────────────────

    def _handle_key(self, key: int) -> bool:
        """Return False to quit."""
        if key in (ord("q"), 27):              # Q or ESC
            return False

        elif key == 13:                        # ENTER
            raw = self.input_text.strip()
            if raw:
                added = []
                for cls in [c.strip().lower() for c in raw.split(",")]:
                    if cls:
                        self.targets.add(cls)
                        added.append(cls)
                self.input_text = ""
                self.renderer.add_alert(f"Added: {', '.join(added)}", Config.SUCCESS_COLOR)

        elif key == 8:                         # BACKSPACE
            self.input_text = self.input_text[:-1]

        elif key == ord("c"):
            self.targets.clear()
            self.tracker.reset()
            self.renderer.add_alert("Cleared all targets", Config.WARN_COLOR)

        elif key == ord("r"):
            self.tracker.reset()
            self.renderer.add_alert("Tracker reset", Config.ACCENT_COLOR)

        elif key == ord("h"):
            self.show_heatmap = not self.show_heatmap
            state = "ON" if self.show_heatmap else "OFF"
            self.renderer.add_alert(f"Heatmap {state}")

        elif key == ord("s"):
            self._save_screenshot()

        elif key in (ord("+"), ord("=")):
            Config.CONFIDENCE_THRESHOLD = round(
                min(0.95, Config.CONFIDENCE_THRESHOLD + 0.05), 2
            )
            self.renderer.add_alert(
                f"Confidence → {Config.CONFIDENCE_THRESHOLD:.0%}", Config.ACCENT_COLOR
            )

        elif key == ord("-"):
            Config.CONFIDENCE_THRESHOLD = round(
                max(0.10, Config.CONFIDENCE_THRESHOLD - 0.05), 2
            )
            self.renderer.add_alert(
                f"Confidence → {Config.CONFIDENCE_THRESHOLD:.0%}", Config.ACCENT_COLOR
            )

        elif 32 <= key <= 126:                 # printable ASCII
            self.input_text += chr(key)

        return True

    # ── Screenshot helper ──────────────────────────────────────────────────────

    def _save_screenshot(self) -> None:
        if self._last_frame is None:
            return
        ts   = int(time.time())
        path = Path(f"screenshot_{ts}.jpg")
        cv2.imwrite(str(path), self._last_frame)
        self.renderer.add_alert(f"Screenshot → {path.name}", (0, 215, 255))

    # ── Autocomplete suggestions ───────────────────────────────────────────────

    def _compute_suggestions(self, prefix: str, detected: List[str]) -> List[str]:
        if not prefix:
            return detected[:5]
        all_cls = self.detector.get_available_classes()
        return [c for c in all_cls if c.startswith(prefix) and c not in self.targets][:5]

    # ── FPS ───────────────────────────────────────────────────────────────────

    def _tick_fps(self) -> None:
        self._frame_cnt += 1
        elapsed = time.perf_counter() - self._fps_ts
        if elapsed >= 1.0:
            self._fps = self._frame_cnt / elapsed
            self._frame_cnt = 0
            self._fps_ts = time.perf_counter()

    # ── Main loop ─────────────────────────────────────────────────────────────

    def run(self) -> None:
        self.video.start()
        self.voice.start()
        self.running = True

        cv2.namedWindow("Roboyaan Tracker", cv2.WINDOW_NORMAL)
        cv2.resizeWindow("Roboyaan Tracker",
                         Config.FRAME_WIDTH + Config.PANEL_WIDTH,
                         Config.FRAME_HEIGHT)

        while self.running:
            # ── Grab frame ──
            frame = self.video.read()
            if frame is None:
                cv2.waitKey(10)
                continue

            # ── Detect ──
            detections = self.detector.detect(frame)
            self._detected_cls = self.detector.classes_in_frame(detections)

            # ── Track ──
            tracks, ghosts = self.tracker.update(detections, frame, self.targets)

            # ── Heatmap accumulation ──
            if self.show_heatmap:
                self.renderer.update_heatmap(frame, tracks)

            # ── Render: heatmap base ──
            if self.show_heatmap:
                self.renderer.draw_heatmap(frame)

            # ── Render: ghost silhouettes ──
            for ghost in ghosts:
                self.renderer.draw_ghost(frame, ghost)

            # ── Render: active tracks ──
            for track in tracks:
                color = self.renderer.color_for(track.cls)
                x1, y1, x2, y2 = (int(v) for v in track.bbox)

                # Motion trail
                self.renderer.draw_trail(frame, track.trail, color)

                # Green flash on first lock
                self.renderer.draw_new_lock_flash(frame, track)

                # Solid bounding rectangle
                cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2, cv2.LINE_AA)

                # Animated corner brackets on top
                self.renderer.draw_animated_brackets(frame, x1, y1, x2, y2, color, track.id)

                # Name label with filled background
                conf_pct = int(track.conf * 100)
                label = f" {track.cls.upper()}  #{track.id}  {conf_pct}% "
                font, scale, thick = cv2.FONT_HERSHEY_DUPLEX, 0.60, 1
                (tw, th), bl = cv2.getTextSize(label, font, scale, thick)
                tag_y1 = max(0, y1 - th - 8)
                tag_y2 = y1
                tag_x2 = min(frame.shape[1], x1 + tw + 4)
                cv2.rectangle(frame, (x1, tag_y1), (tag_x2, tag_y2), color, cv2.FILLED)
                cv2.putText(frame, label, (x1 + 2, y1 - 6),
                            font, scale, (255, 255, 255), thick, cv2.LINE_AA)

                # Confidence bar
                bar_w = x2 - x1
                filled = int(bar_w * track.conf)
                cv2.rectangle(frame, (x1, y1), (x1 + filled, y1 + 4), color, cv2.FILLED)
                cv2.rectangle(frame, (x1, y1), (x2,           y1 + 4), (60, 60, 60), 1)

            # ── Render: mini-map ──
            self.renderer.draw_minimap(frame, tracks)

            # ── Render: info panel ──
            suggestions = self._compute_suggestions(self.input_text, self._detected_cls)
            self.renderer.draw_info_panel(
                frame,
                fps=self._fps,
                inference_ms=self.detector.inference_ms,
                targets=self.targets,
                tracks=tracks,
                voice_status=self.voice.status,
                last_heard=self.voice.last_heard,
                show_heatmap=self.show_heatmap,
                conf_threshold=Config.CONFIDENCE_THRESHOLD,
                available_classes=self.detector.get_available_classes(),
                detected_classes=self._detected_cls,
            )

            # ── Render: input bar ──
            self.renderer.draw_input_bar(frame, self.input_text, suggestions)

            # ── Render: alert toasts ──
            self.renderer.draw_alerts(frame)


            # ── FPS tick ──
            self._tick_fps()

            self._last_frame = frame.copy()
            cv2.imshow("Roboyaan Tracker", frame)

            key = cv2.waitKey(1) & 0xFF
            if not self._handle_key(key):
                break

        self._shutdown()

    # ── Cleanup ───────────────────────────────────────────────────────────────

    def _shutdown(self) -> None:
        self.running = False
        print("\n[Shutdown] Stopping threads …")
        self.video.stop()
        self.voice.stop()
        cv2.destroyAllWindows()
        print("[Shutdown] Done. Goodbye!")
