"""
DINOv3 demo: object tracking by feature matching (opens the fullscreen presenter on this demo).

Usage:
    python DINO_track.py              # webcam
    python DINO_track.py video.mp4    # video file
Keys: space = pause/resume (pause, then drag a box), c = clear, Left/Right = other demos, q = quit
"""
import sys
from DINO_demos import run

run(start="track", video=sys.argv[1] if len(sys.argv) > 1 else None)
