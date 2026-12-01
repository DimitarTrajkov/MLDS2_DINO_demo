"""
DINOv3 demo: click-a-patch similarity heatmap (opens the fullscreen presenter on this demo).

Usage:
    python DINO_similarity.py            # webcam
    python DINO_similarity.py img.jpg    # still image
Keys: click = pick reference, c = clear, Left/Right = other demos, q = quit
"""
import sys
from DINO_demos import run

run(start="sim", sim_image=sys.argv[1] if len(sys.argv) > 1 else None)
