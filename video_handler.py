import threading
import time
import cv2

from config import Config


class VideoHandler:
    """
    Thread-safe, non-blocking camera wrapper.

    Usage::

        cam = VideoHandler()
        cam.start()
        frame = cam.read()   # always returns the latest frame (or None)
        cam.stop()
    """

    def __init__(self):
        self._cap = cv2.VideoCapture(Config.CAMERA_INDEX, cv2.CAP_DSHOW
                                     if _is_windows() else cv2.CAP_ANY)

        # Request resolution / FPS (camera may ignore these)
        self._cap.set(cv2.CAP_PROP_FRAME_WIDTH,  Config.FRAME_WIDTH)
        self._cap.set(cv2.CAP_PROP_FRAME_HEIGHT, Config.FRAME_HEIGHT)
        self._cap.set(cv2.CAP_PROP_FPS,          Config.TARGET_FPS)
        self._cap.set(cv2.CAP_PROP_BUFFERSIZE,   1)   # minimise latency

        self._frame: cv2.Mat | None = None
        self._lock   = threading.Lock()
        self._thread: threading.Thread | None = None
        self._running = False

        # Metrics
        self.capture_fps   = 0.0
        self._frame_count  = 0
        self._fps_ts       = time.perf_counter()

        if not self._cap.isOpened():
            raise RuntimeError(
                f"Could not open camera index {Config.CAMERA_INDEX}. "
                "Check your camera connection or change Config.CAMERA_INDEX."
            )

        # Read actual resolution from the camera
        self.width  = int(self._cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        self.height = int(self._cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    # ── Public API ─────────────────────────────────────────────────────────────

    def start(self) -> None:
        """Start the background capture thread."""
        self._running = True
        self._thread = threading.Thread(
            target=self._capture_loop, name="CaptureThread", daemon=True
        )
        self._thread.start()

    def read(self) -> cv2.Mat | None:
        """Return the most-recent frame (thread-safe copy), or None."""
        with self._lock:
            return None if self._frame is None else self._frame.copy()

    def stop(self) -> None:
        """Signal the capture thread to stop and release the camera."""
        self._running = False
        if self._thread:
            self._thread.join(timeout=2.0)
        self._cap.release()

    def is_opened(self) -> bool:
        return self._cap.isOpened()

    # ── Internal ───────────────────────────────────────────────────────────────

    def _capture_loop(self) -> None:
        while self._running:
            ok, frame = self._cap.read()
            if not ok:
                time.sleep(0.01)
                continue

            with self._lock:
                self._frame = frame

            # Rolling FPS counter
            self._frame_count += 1
            elapsed = time.perf_counter() - self._fps_ts
            if elapsed >= 1.0:
                self.capture_fps = self._frame_count / elapsed
                self._frame_count = 0
                self._fps_ts = time.perf_counter()


def _is_windows() -> bool:
    import sys
    return sys.platform.startswith("win")

