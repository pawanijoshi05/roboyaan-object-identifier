import queue
import re
import threading
import time
from typing import Callable, Optional

# Graceful fallback if speech_recognition / pyaudio are missing
try:
    import speech_recognition as sr
    _SR_AVAILABLE = True
except ImportError:
    _SR_AVAILABLE = False

# Word-to-digit map for confidence commands ("sixty" → 60)
_WORD_DIGITS = {
    "ten": 10, "twenty": 20, "thirty": 30, "forty": 40, "fifty": 50,
    "sixty": 60, "seventy": 70, "eighty": 80, "ninety": 90,
}

# Verb prefixes for each command type
_ADD_VERBS    = {"add", "track", "detect", "find", "follow", "watch"}
_REMOVE_VERBS = {"remove", "stop", "untrack", "ignore", "drop"}
_CLEAR_WORDS  = {"clear", "reset targets", "clear all", "wipe", "stop all"}
_RESET_WORDS  = {"reset", "reset tracker", "restart"}


class VoiceController:
    """
    Background voice-command processor.

    Parameters
    ----------
    callback : callable(command: str, arg: str | None)
        Called from the voice thread whenever a command is recognised.
        ``command`` is one of: ``'add'``, ``'remove'``, ``'clear'``,
        ``'reset'``, ``'confidence'``.
        ``arg`` carries the object name or numeric value (or ``None``).
    """

    def __init__(self, callback: Callable[[str, Optional[str]], None]) -> None:
        self.callback   = callback
        self.available  = _SR_AVAILABLE
        self.status     = "Disabled (install SpeechRecognition + pyaudio)" \
                          if not _SR_AVAILABLE else "Idle"
        self.last_heard: str = ""
        self._running   = False
        self._thread: Optional[threading.Thread] = None
        self._cmd_queue: queue.Queue = queue.Queue()

    # ── Public API ─────────────────────────────────────────────────────────────

    def start(self) -> None:
        if not self.available:
            return
        self._running = True
        self._thread = threading.Thread(
            target=self._listen_loop, name="VoiceThread", daemon=True
        )
        self._thread.start()

    def stop(self) -> None:
        self._running = False

    # ── Internal ───────────────────────────────────────────────────────────────

    def _listen_loop(self) -> None:
        recogniser = sr.Recognizer()
        recogniser.dynamic_energy_threshold = True
        recogniser.energy_threshold         = 300
        recogniser.pause_threshold          = 0.7

        try:
            mic = sr.Microphone()
        except OSError:
            self.status = "No microphone found"
            return

        with mic as source:
            self.status = "Calibrating mic…"
            recogniser.adjust_for_ambient_noise(source, duration=1.2)
            self.status = "Ready"

            while self._running:
                try:
                    self.status = "🎙 Listening…"
                    audio = recogniser.listen(source, timeout=6, phrase_time_limit=6)
                    self.status = "Processing…"
                    text = recogniser.recognize_google(audio).lower().strip()
                    self.last_heard = f'"{text}"'
                    self._parse_and_dispatch(text)
                except sr.WaitTimeoutError:
                    self.status = "Ready (say a command)"
                except sr.UnknownValueError:
                    self.status = "Didn't catch that"
                except sr.RequestError as exc:
                    self.status = f"API error — {exc}"
                except Exception as exc:
                    self.status = f"Error: {exc}"
                    time.sleep(1)

    def _parse_and_dispatch(self, text: str) -> None:
        # ── Clear all ──
        for phrase in _CLEAR_WORDS:
            if phrase in text:
                self.callback("clear", None)
                self.status = "✔ Cleared all targets"
                return

        # ── Reset tracker ──
        for phrase in _RESET_WORDS:
            if text == phrase or text.startswith(phrase + " "):
                self.callback("reset", None)
                self.status = "✔ Tracker reset"
                return

        # ── Confidence <value> ──
        m = re.search(r"confidence\s+(\w+)", text)
        if m:
            val_word = m.group(1)
            val = _WORD_DIGITS.get(val_word) or (
                int(val_word) if val_word.isdigit() else None
            )
            if val and 10 <= val <= 95:
                self.callback("confidence", str(val))
                self.status = f"✔ Confidence → {val}%"
                return

        # ── Add / Remove ──
        for verb in _ADD_VERBS:
            pattern = rf"^{verb}\s+(.+)$"
            m = re.match(pattern, text)
            if m:
                obj = m.group(1).strip()
                self.callback("add", obj)
                self.status = f"✔ Added: {obj}"
                return

        for verb in _REMOVE_VERBS:
            pattern = rf"^{verb}\s+(.+)$"
            m = re.match(pattern, text)
            if m:
                obj = m.group(1).strip()
                self.callback("remove", obj)
                self.status = f"✔ Removed: {obj}"
                return

        # ── Fallback: bare noun(s) → treat as "add" ──
        words = text.split()
        if 1 <= len(words) <= 3 and all(w.isalpha() for w in words):
            self.callback("add", text)
            self.status = f"✔ Added: {text}"

