"""
Same DINOv3 demos as DINO_demos.py, but the camera is your phone running IP Webcam (Pro).

Usage:
    python DINO_demos2.py
    python DINO_demos2.py --url https://10.109.102.54:8080
    python DINO_demos2.py --start track --user me --password secret
    (all other DINO_demos.py options work too: --start, --pair, --classes, --video, ...)

Phone setup: IP Webcam -> "Start server". Phone and PC must be on the same network.
The stream is read from <url>/video (MJPEG). If that fails it falls back to polling
<url>/shot.jpg. http is tried first, then https (self-signed certificate is accepted).
"""
import argparse
import threading
import time

import cv2
import numpy as np
import requests
import urllib3

import DINO_demos

urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)  # IP Webcam uses a self-signed cert

DEFAULT_URL = "http://10.109.102.54:8080"
ROTATIONS = {"ccw": cv2.ROTATE_90_COUNTERCLOCKWISE, "cw": cv2.ROTATE_90_CLOCKWISE,
             "180": cv2.ROTATE_180, "none": None}


def candidate_urls(url):
    url = url.rstrip("/")
    if "://" not in url:
        url = "http://" + url
    host = url.split("://", 1)[1]
    other = ("https://" if url.startswith("http://") else "http://") + host
    return [url, other]


class PhoneCamera:
    """Reads the IP Webcam stream in a background thread; read() returns the newest frame."""
    static = False

    def __init__(self, url=DEFAULT_URL, auth=None, timeout=5, rotate=ROTATIONS["ccw"]):
        self.bases = candidate_urls(url)
        self.rotate = rotate
        self.auth, self.timeout = auth, timeout
        self.frame, self.lock = None, threading.Lock()
        self.status = "connecting..."
        self.running = True
        self.session = requests.Session()
        self.thread = threading.Thread(target=self._loop, daemon=True)
        self.thread.start()

    # -- background reader
    def _set(self, jpg):
        img = cv2.imdecode(np.frombuffer(jpg, np.uint8), cv2.IMREAD_COLOR)
        if img is not None:
            if self.rotate is not None:
                img = cv2.rotate(img, self.rotate)
            with self.lock:
                self.frame = img

    def _mjpeg(self, base):
        with self.session.get(base + "/video", stream=True, timeout=self.timeout,
                              auth=self.auth, verify=False) as r:
            r.raise_for_status()
            self.status = f"streaming {base}/video"
            print(f"[phone] {self.status}")
            buf = b""
            for chunk in r.iter_content(chunk_size=16384):
                if not self.running:
                    return
                buf += chunk
                end = buf.rfind(b"\xff\xd9")           # last complete JPEG in the buffer
                if end == -1:
                    if len(buf) > 8_000_000:
                        buf = b""
                    continue
                start = buf.rfind(b"\xff\xd8", 0, end)
                if start != -1:
                    self._set(buf[start:end + 2])     # skip older frames -> lowest latency
                buf = buf[end + 2:]
        raise ConnectionError("stream ended")

    def _shots(self, base):
        self.status = f"polling {base}/shot.jpg"
        print(f"[phone] {self.status}")
        while self.running:
            r = self.session.get(base + "/shot.jpg", timeout=self.timeout, auth=self.auth, verify=False)
            r.raise_for_status()
            self._set(r.content)

    def _loop(self):
        while self.running:
            for base in self.bases:
                for method in (self._mjpeg, self._shots):
                    if not self.running:
                        return
                    try:
                        method(base)
                    except Exception as e:  # noqa: BLE001 - keep retrying whatever goes wrong
                        self.status = f"{base}: {type(e).__name__}"
                        print(f"[phone] {method.__name__[1:]} failed on {base}: {e}")
            time.sleep(1.0)  # everything failed -> wait and retry (phone asleep, server stopped, ...)

    # -- same interface as DINO_demos.Camera
    def read(self):
        with self.lock:
            return None if self.frame is None else self.frame.copy()

    def release(self):
        self.running = False
        self.session.close()


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="DINOv3 demos using a phone running IP Webcam as the camera.")
    ap.add_argument("--url", default=DEFAULT_URL, help=f"IP Webcam address (default {DEFAULT_URL})")
    ap.add_argument("--user", help="IP Webcam login, if you set one in the app")
    ap.add_argument("--password")
    ap.add_argument("--rotate", choices=list(ROTATIONS), default="ccw",
                    help="rotate the phone image (default ccw = 90 deg counterclockwise)")
    ap.add_argument("--start", choices=DINO_demos.ORDER, default="pca")
    ap.add_argument("--pair", nargs=2, metavar=("A", "B"))
    ap.add_argument("--pca-image")
    ap.add_argument("--sim-image")
    ap.add_argument("--video")
    ap.add_argument("--classes", nargs="+")
    a = ap.parse_args()

    auth = (a.user, a.password or "") if a.user else None
    # DINO_demos.run() builds its camera with Camera(camera): swap in the phone reader
    DINO_demos.Camera = lambda url: PhoneCamera(url, auth, rotate=ROTATIONS[a.rotate])
    DINO_demos.run(a.start, a.pair, a.pca_image, a.sim_image, a.video, a.classes, a.url)
