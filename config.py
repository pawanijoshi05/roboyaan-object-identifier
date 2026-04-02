class Config:
    # ── Camera ─────────────────────────────────────────────────────────────────
    CAMERA_INDEX    = 0        # 0 = default webcam; change to 1,2 for USB cams
    FRAME_WIDTH     = 1280
    FRAME_HEIGHT    = 720
    TARGET_FPS      = 30

    # ── YOLO ───────────────────────────────────────────────────────────────────
    YOLO_MODEL             = "yolov8n.pt"   # n=nano(fast), s=small, m=medium, l=large
    CONFIDENCE_THRESHOLD   = 0.45           # [0.0–1.0] lower = more detections
    IOU_THRESHOLD          = 0.45           # [0.0–1.0] NMS overlap threshold
    DEVICE                 = "cpu"          # "cpu" | "cuda" | "mps" (Apple Silicon)

    # ── DeepSORT ───────────────────────────────────────────────────────────────
    # MAX_AGE: frames to keep a track alive without a matching detection.
    #   ↑ Higher → better re-ID after occlusion, but more ghost tracks.
    #   ↓ Lower  → faster cleanup of lost objects, but more ID switches.
    DEEPSORT_MAX_AGE            = 40

    # N_INIT: consecutive detections needed before a track is "confirmed".
    #   ↑ Higher → fewer false tracks; ↓ Lower → faster lock-on.
    DEEPSORT_N_INIT             = 3

    # MAX_COSINE_DISTANCE: appearance-feature similarity threshold.
    #   ↓ Lower (0.2–0.3) → stricter re-ID, fewer swaps, but may miss re-entry.
    #   ↑ Higher (0.5–0.7) → looser matching, easier re-ID after long absence.
    DEEPSORT_MAX_COSINE_DISTANCE = 0.35

    # NN_BUDGET: max stored appearance descriptors per track (None = unlimited).
    DEEPSORT_NN_BUDGET          = 100

    # Embedder model for appearance features ("mobilenet" is GPU-optional).
    # Options: "mobilenet" | "torchreid" | "clip_RN50" | "clip_ViT-B/32"
    DEEPSORT_EMBEDDER           = "mobilenet"

    # ── Kalman / EMA Smoothing ─────────────────────────────────────────────────
    # SMOOTHING_ALPHA: weight given to the NEW bbox vs. smoothed history.
    #   0.0 = completely static (never updates); 1.0 = no smoothing (raw jitter)
    #   Good range: 0.5 – 0.75
    SMOOTHING_ALPHA = 0.62

    # ── Motion Trail ───────────────────────────────────────────────────────────
    TRAIL_MAX_LENGTH  = 45    # number of past centre-points to draw
    TRAIL_MIN_DISPLAY = 2     # don't draw trail if fewer points than this

    # ── Ghost Re-ID ────────────────────────────────────────────────────────────
    GHOST_DISPLAY_SECONDS = 5.0    # how long to show last-known ghost box

    # ── UI / Overlay ───────────────────────────────────────────────────────────
    PANEL_WIDTH  = 290          # left info panel width in pixels
    PANEL_ALPHA  = 0.82         # panel transparency (0=invisible, 1=opaque)
    INPUT_BAR_H  = 44           # bottom input bar height

    # ── Class Colours (BGR) ────────────────────────────────────────────────────
    # Each tracked class gets one of these colours, cycling if needed.
    CLASS_COLORS = [
        (0,   255, 128),   # neon green
        (0,   165, 255),   # orange
        (147,  20, 255),   # violet
        (0,   255, 255),   # cyan
        (255,   0, 127),   # hot pink
        (30,  144, 255),   # dodger blue
        (0,   215, 255),   # gold
        (255,   0, 255),   # magenta
        (128, 255,   0),   # chartreuse
        (255, 128,   0),   # azure
    ]

    # ── Named UI colours ───────────────────────────────────────────────────────
    ACCENT_COLOR  = (0,   200, 255)   # panel headings / dividers
    TEXT_COLOR    = (210, 210, 220)   # general label text
    DIM_COLOR     = (110, 110, 140)   # secondary / dim text
    SUCCESS_COLOR = (0,   255, 100)   # positive status
    WARN_COLOR    = (0,   165, 255)   # orange warning
    DANGER_COLOR  = (0,    60, 255)   # red alert

