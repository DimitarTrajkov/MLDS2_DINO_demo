"""
DINOv3 demo: live few-shot classifier, no training (opens the fullscreen presenter on this demo).

Usage:
    python DINO_fewshot.py                       # classes "class 1".."class 9"
    python DINO_fewshot.py mug phone hand empty  # your own class names (keys 1, 2, 3, 4)
Keys: 1-9 = add example, c = clear, Left/Right = other demos, q = quit
"""
import sys
from DINO_demos import run

run(start="fewshot", classes=sys.argv[1:] or None)
