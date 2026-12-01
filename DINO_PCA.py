"""
DINOv3 demo: PCA of patch features shown as RGB (opens the fullscreen presenter on this demo).

Usage:
    python DINO_PCA.py              # webcam
    python DINO_PCA.py photo.jpg    # still image
Keys: r = refit colours, Left/Right = other demos, q = quit
"""
import sys
from DINO_demos import run

run(start="pca", pca_image=sys.argv[1] if len(sys.argv) > 1 else None)
