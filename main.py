"""
main.py — Entry point for Roboyaan Target Tracking System.

Run:
    python main.py
"""

import sys
 
# Friendly check for Python version
if sys.version_info < (3, 10):
    sys.exit("Python 3.10+ is required. Please upgrade.")
 
from app import TrackingApp
 
 
def main() -> None:
    try:
        app = TrackingApp()
        app.run()
    except RuntimeError as exc:
        print(f"\n[ERROR] {exc}")
        sys.exit(1)
    except KeyboardInterrupt:
        print("\n[INFO] Interrupted by user.")
 
 
if __name__ == "__main__":
    main()
 