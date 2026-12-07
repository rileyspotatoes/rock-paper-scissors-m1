"""Terminal entry point for analyzing a four-hand image (no UI).

Usage:
  python main.py sample_images/sample_1.jpg

Same as analyze_image.py — see that file for --layout and other options.
"""

from analyze_image import main

if __name__ == "__main__":
    raise SystemExit(main())