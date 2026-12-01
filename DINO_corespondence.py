"""
DINOv3 demo: semantic correspondence between two images (opens the fullscreen presenter on this demo).

Usage:
    python DINO_corespondence.py                  # uses cat.jpg and dog.jpg
    python DINO_corespondence.py a.jpg b.jpg
Keys: click = match, m = auto matches, h = heatmap, c = clear, Left/Right = other demos, q = quit
"""
import sys
from DINO_demos import run

run(start="corr", pair=sys.argv[1:3] if len(sys.argv) > 2 else None)
