"""
All DINOv3 demos in ONE fullscreen window. The model and webcam load once,
so you can switch between demos instantly while presenting.

Usage:
    python DINO_demos.py
    python DINO_demos.py --start corr --classes mug phone hand empty

Switch demo : Left/Right arrows, PgUp/PgDn (presentation clicker), Tab, or F1-F5
Other keys  : F = toggle fullscreen, Q / Esc = quit  (each demo shows its own keys at the bottom)

Options:
    --start {pca,sim,corr,fewshot,track}   demo to open first
    --pair A.jpg B.jpg                     images for the correspondence demo (default cat.jpg dog.jpg)
    --pca-image / --sim-image IMG          use a still image instead of the webcam
    --video VIDEO                          use a video file for the tracking demo
    --classes NAME ...                     class names for the few-shot demo (keys 1, 2, 3, ...)
    --camera N                             webcam index (default 0)

Setup:
    pip install torch transformers>=4.56 opencv-python pillow
    hf auth login     # DINOv3 weights are gated: accept the license on the model page first
"""
import argparse
import ctypes
import os
from functools import lru_cache

import cv2
import numpy as np

torch = F = None  # imported lazily (load_torch) so the camera window opens instantly


def load_torch():
    global torch, F
    import torch as _torch
    import torch.nn.functional as _F
    torch, F = _torch, _F

try:
    from PIL import Image, ImageDraw, ImageFont
except ImportError:
    Image = None

HERE = os.path.dirname(os.path.abspath(__file__))
MODEL = "facebook/dinov3-vits16-pretrain-lvd1689m"  # smallest: ViT-S/16, 21M params
SIZE, PATCH = 448, 16                                # 28 x 28 = 784 patches
GRID = SIZE // PATCH
WIN = "DINOv3 demos"

# key codes from cv2.waitKeyEx (Windows, then Linux/GTK)
K_NEXT = {2555904, 2228224, 2621440, 65363, 65366, 65364, 9}   # Right, PgDn, Down, Tab
K_PREV = {2424832, 2162688, 2490368, 65361, 65365, 65362}      # Left, PgUp, Up
K_FKEYS = {0x700000 + i: i for i in range(5)} | {65470 + i: i for i in range(5)}  # F1-F5


# ----------------------------------------------------------------------------- model
class Dino:
    def __init__(self):
        from transformers import AutoModel
        self.dev = "cuda" if torch.cuda.is_available() else "cpu"
        self.model = AutoModel.from_pretrained(MODEL).to(self.dev).eval()
        self.n_skip = 1 + self.model.config.num_register_tokens  # CLS + register tokens
        self.mean = torch.tensor([0.485, 0.456, 0.406], device=self.dev).view(1, 3, 1, 1)
        self.std = torch.tensor([0.229, 0.224, 0.225], device=self.dev).view(1, 3, 1, 1)

    def __call__(self, bgr):
        """Return raw CLS (D,) and raw patch features (GRID*GRID, D)."""
        rgb = cv2.cvtColor(cv2.resize(bgr, (SIZE, SIZE)), cv2.COLOR_BGR2RGB)
        with torch.inference_mode():
            x = torch.from_numpy(rgb).to(self.dev).permute(2, 0, 1)[None].float() / 255
            x = (x - self.mean) / self.std
            with torch.autocast(device_type=self.dev, dtype=torch.float16, enabled=self.dev == "cuda"):
                tokens = self.model(pixel_values=x).last_hidden_state[0].float()
        return tokens[0], tokens[self.n_skip:]


DINO = None  # set in run()


# ----------------------------------------------------------------------------- frame sources
class Camera:
    static = False

    def __init__(self, index=0):
        self.index, self.cap = index, None

    def read(self):
        if self.cap is None:
            self.cap = cv2.VideoCapture(self.index, cv2.CAP_DSHOW) if os.name == "nt" else cv2.VideoCapture(self.index)
            if not self.cap.isOpened():
                self.cap = cv2.VideoCapture(self.index)
        ok, frame = self.cap.read()
        return frame if ok else None

    def release(self):
        if self.cap is not None:
            self.cap.release()


class StillImage:
    static = True

    def __init__(self, path):
        self.img = cv2.imread(path)

    def read(self):
        return self.img

    def release(self):
        pass


class VideoFile:
    static = False

    def __init__(self, path):
        self.cap = cv2.VideoCapture(path)

    def read(self):
        ok, frame = self.cap.read()
        if not ok:  # loop the video
            self.cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            ok, frame = self.cap.read()
        return frame if ok else None

    def release(self):
        self.cap.release()


# ----------------------------------------------------------------------------- drawing helpers
def heat_overlay(img, s):
    """img: (SIZE, SIZE, 3) uint8, s: (GRID, GRID) floats in [0, 1]."""
    h = cv2.resize((s * 255).astype(np.uint8), (SIZE, SIZE), interpolation=cv2.INTER_CUBIC)
    return cv2.addWeighted(img, 0.45, cv2.applyColorMap(h, cv2.COLORMAP_JET), 0.55, 0)


def patch_index(x, y):
    return min(y // PATCH, GRID - 1) * GRID + min(x // PATCH, GRID - 1)


def patch_center(j):
    return (j % GRID) * PATCH + PATCH // 2, (j // GRID) * PATCH + PATCH // 2


def placeholder(msg, w=2 * SIZE, h=SIZE):
    img = np.full((h, w, 3), 70, np.uint8)
    (tw, th), _ = cv2.getTextSize(msg, cv2.FONT_HERSHEY_SIMPLEX, 1.0, 2)
    cv2.putText(img, msg, ((w - tw) // 2, (h + th) // 2), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (240, 240, 240), 2, cv2.LINE_AA)
    return img


@lru_cache(maxsize=None)
def get_font(px, bold):
    if Image is None:
        return None
    for name in (["segoeuib.ttf", "arialbd.ttf", "DejaVuSans-Bold.ttf"] if bold
                 else ["segoeui.ttf", "arial.ttf", "DejaVuSans.ttf"]):
        try:
            return ImageFont.truetype(name, px)
        except OSError:
            pass
    return None


def draw_texts(img, items):
    """items: (text, x, y_top, px, bgr, bold, centered). Uses nice fonts via PIL if available."""
    if get_font(20, False) is not None:
        pil = Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
        d = ImageDraw.Draw(pil)
        for text, x, y, px, col, bold, center in items:
            d.text((x, y), text, font=get_font(px, bold), fill=tuple(col[::-1]), anchor="mt" if center else "lt")
        return cv2.cvtColor(np.asarray(pil), cv2.COLOR_RGB2BGR)
    for text, x, y, px, col, bold, center in items:  # plain OpenCV fallback
        text = text.replace("←", "<-").replace("→", "->").replace("·", "|")
        scale, th = px / 32, max(1, px // (12 if bold else 20))
        (w, h), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, th)
        cv2.putText(img, text, (x - w // 2 if center else x, y + h), cv2.FONT_HERSHEY_SIMPLEX, scale, col, th, cv2.LINE_AA)
    return img


def screen_size():
    try:
        try:
            ctypes.windll.shcore.SetProcessDpiAwareness(2)
        except Exception:
            ctypes.windll.user32.SetProcessDPIAware()
        u = ctypes.windll.user32
        return u.GetSystemMetrics(0), u.GetSystemMetrics(1)
    except Exception:
        return 1920, 1080


# ----------------------------------------------------------------------------- demos
class Demo:
    title, lines, keys = "", [], ""
    bg, accent = (245, 245, 245), (60, 60, 60)  # BGR
    wait = 1  # ms for waitKey

    def __init__(self, src=None):
        self.src = src
        self._cache = None

    def features(self, frame):
        """Encode a frame; still images are encoded only once."""
        if self.src is not None and self.src.static:
            if self._cache is None:
                self._cache = DINO(frame)
            return self._cache
        return DINO(frame)

    def enter(self):
        pass

    def frame(self):
        raise NotImplementedError

    def mouse(self, event, x, y, inside):
        pass

    def key(self, k):
        pass


class PCADemo(Demo):
    title = "What DINOv3 sees"
    lines = ["Every 16x16 patch becomes a feature vector. PCA squeezes it to 3 numbers = RGB colour.",
             "Same colour = similar features, so object parts group together without any labels."]
    keys = "R  refit colours"
    bg, accent = (250, 238, 226), (170, 90, 20)

    def __init__(self, src):
        super().__init__(src)
        self.pca = None  # fitted once and reused so colours stay stable between frames
        self.wait = 30 if src.static else 1

    def frame(self):
        img = self.src.read()
        if img is None:
            return placeholder("no camera / image")
        f = self.features(img)[1]
        if self.pca is None:
            mean = f.mean(0)
            _, _, V = torch.pca_lowrank(f - mean, q=3, center=False)
            proj = (f - mean) @ V
            self.pca = (mean, V, proj.min(0).values, proj.max(0).values)
        mean, V, lo, hi = self.pca
        p = (((f - mean) @ V - lo) / (hi - lo)).clamp(0, 1)
        viz = (p.reshape(GRID, GRID, 3).cpu().numpy() * 255).astype(np.uint8)
        viz = cv2.resize(viz, (SIZE, SIZE), interpolation=cv2.INTER_NEAREST)  # keep patch grid visible
        return np.hstack([cv2.resize(img, (SIZE, SIZE)), viz])

    def key(self, k):
        if k == ord("r"):
            self.pca = None


class SimilarityDemo(Demo):
    title = "Patch similarity"
    lines = ["Click a point (e.g. your eye). Every patch is coloured by how similar its features are.",
             "Red = same meaning, so the other eye lights up too: DINO learned parts, not pixels."]
    keys = "Click  pick a point     C  clear"
    bg, accent = (230, 246, 232), (50, 130, 40)

    def __init__(self, src):
        super().__init__(src)
        self.ref = self.ref_pt = self.click = None
        self.wait = 30 if src.static else 1

    def mouse(self, event, x, y, inside):
        if event == cv2.EVENT_LBUTTONDOWN and inside:
            self.click = (x % SIZE, y)  # clicks on either panel map to the same patch

    def key(self, k):
        if k == ord("c"):
            self.ref = None

    def frame(self):
        frame = self.src.read()
        if frame is None:
            return placeholder("no camera / image")
        f = F.normalize(self.features(frame)[1], dim=-1)
        img = cv2.resize(frame, (SIZE, SIZE))
        if self.click is not None:
            self.ref_pt, self.click = self.click, None
            self.ref = f[patch_index(*self.ref_pt)].clone()

        left = img.copy()
        if self.ref is not None:
            sim = (f @ self.ref).reshape(GRID, GRID)
            s = ((sim - sim.min()) / (sim.max() - sim.min() + 1e-6)).cpu().numpy()
            right = heat_overlay(img, s)
            if self.src.static:
                cv2.circle(left, self.ref_pt, 7, (0, 255, 0), 2)
        else:
            right = img.copy()
            cv2.putText(right, "click a point", (8, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2, cv2.LINE_AA)
        return np.hstack([left, right])


class CorrespondenceDemo(Demo):
    title = "Matching parts across images"
    lines = ["Click a part in one image: a line goes to the most similar patch in the other one.",
             "Ears match ears, eyes match eyes. Different animals, zero training."]
    keys = "Click  match     M  auto-match     H  heatmap on/off     C  clear"
    bg, accent = (214, 244, 252), (0, 120, 200)
    wait = 30
    N_AUTO = 25

    def __init__(self, paths):
        super().__init__(None)
        raw = [cv2.imread(p) for p in paths]
        self.ok = all(im is not None for im in raw)
        self.missing = [p for p, im in zip(paths, raw) if im is None]
        self.imgs = [cv2.resize(im, (SIZE, SIZE)) for im in raw] if self.ok else []
        self.feats = None
        self.matches, self.heat, self.show_heat, self.click = [], None, True, None

    def enter(self):
        if self.ok and self.feats is None:
            self.feats = [F.normalize(DINO(im)[1], dim=-1) for im in self.imgs]

    def mouse(self, event, x, y, inside):
        if event == cv2.EVENT_LBUTTONDOWN and inside:
            self.click = (x, y)

    @staticmethod
    def color(k):
        hue = np.uint8([[[(k * 37) % 180, 230, 255]]])
        return tuple(int(c) for c in cv2.cvtColor(hue, cv2.COLOR_HSV2BGR)[0, 0])

    def key(self, k):
        if k == ord("c"):
            self.matches, self.heat = [], None
        elif k == ord("h"):
            self.show_heat = not self.show_heat
        elif k == ord("m") and self.feats:
            # mutual nearest neighbours: A->B best match and B->A best match agree
            S = self.feats[0] @ self.feats[1].T
            ab, ba = S.argmax(1), S.argmax(0)
            idx_a = torch.arange(S.shape[0], device=S.device)
            mutual = idx_a[ba[ab] == idx_a]
            top = mutual[S[mutual, ab[mutual]].argsort(descending=True)[:self.N_AUTO]]
            self.matches = [(patch_center(int(i)), patch_center(int(ab[i]))) for i in top]
            self.heat = None

    def frame(self):
        if not self.ok:
            return placeholder("could not read: " + ", ".join(os.path.basename(p) for p in self.missing))
        self.enter()
        if self.click is not None:
            x, y = self.click
            self.click = None
            src = 0 if x < SIZE else 1
            dst = 1 - src
            pt = (x % SIZE, y)
            sim = self.feats[dst] @ self.feats[src][patch_index(*pt)]
            best = patch_center(int(sim.argmax()))
            self.matches.append((pt, best) if src == 0 else (best, pt))
            s = ((sim - sim.min()) / (sim.max() - sim.min() + 1e-6)).reshape(GRID, GRID)
            self.heat = (dst, s.cpu().numpy())

        panels = [im.copy() for im in self.imgs]
        if self.heat is not None and self.show_heat:
            panels[self.heat[0]] = heat_overlay(self.imgs[self.heat[0]], self.heat[1])
        canvas = np.hstack(panels)
        for k, (pa, pb) in enumerate(self.matches):
            c = self.color(k)
            pb_shift = (pb[0] + SIZE, pb[1])
            cv2.line(canvas, pa, pb_shift, c, 2, cv2.LINE_AA)
            cv2.circle(canvas, pa, 5, c, -1)
            cv2.circle(canvas, pb_shift, 5, c, -1)
        return canvas


class FewShotDemo(Demo):
    title = "Few-shot classifier"
    lines = ["Show an object and press 1-9 to save it as an example of that class.",
             "Each frame gets the class with the most similar average feature. No training at all."]
    keys = "1-9  add example to class     C  clear all"
    bg, accent = (236, 228, 252), (120, 50, 200)
    TEMP = 0.05   # softmax temperature for the confidence bars
    PANEL_W = 340

    def __init__(self, src, classes=None):
        super().__init__(src)
        self.custom = bool(classes)
        self.names = list(classes[:9]) if classes else [f"class {i}" for i in range(1, 10)]
        self.bank = {}   # class index -> list of CLS embeddings
        self.last = None

    def key(self, k):
        if k == ord("c"):
            self.bank = {}
        elif ord("1") <= k <= ord("9") and k - ord("1") < len(self.names) and self.last is not None:
            self.bank.setdefault(k - ord("1"), []).append(self.last.clone())

    def panel(self, h, probs, sims, best):
        p = np.full((h, self.PANEL_W, 3), 250, np.uint8)
        y = 40
        for k, name in enumerate(self.names):
            n = len(self.bank.get(k, []))
            if n == 0 and k >= 4 and not self.custom:
                continue  # hide unused default slots beyond 4
            active = k == best
            col = (20, 20, 20) if active else (120, 120, 120)
            cv2.putText(p, f"{k + 1}: {name}  ({n})", (12, y), cv2.FONT_HERSHEY_SIMPLEX, 0.65, col, 2 if active else 1, cv2.LINE_AA)
            if probs is not None and n > 0:
                w = int(probs[k] * (self.PANEL_W - 24))
                cv2.rectangle(p, (12, y + 10), (12 + w, y + 28), (90, 190, 110) if active else (190, 190, 190), -1)
                cv2.putText(p, f"cos {sims[k]:.2f}", (self.PANEL_W - 100, y + 25), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (40, 40, 40), 1, cv2.LINE_AA)
            y += 56
        return p

    def frame(self):
        frame = self.src.read()
        if frame is None:
            return placeholder("no camera")
        cls = F.normalize(self.features(frame)[0], dim=-1)
        self.last = cls

        probs = sims = None
        best = -1
        if self.bank:
            keys = sorted(self.bank)
            protos = F.normalize(torch.stack([torch.stack(self.bank[k]).mean(0) for k in keys]), dim=-1)
            s = protos @ cls
            pr = torch.softmax(s / self.TEMP, 0)
            sims = {k: s[i].item() for i, k in enumerate(keys)}
            probs = {k: pr[i].item() for i, k in enumerate(keys)}
            best = keys[int(s.argmax())]

        view = cv2.resize(frame, (int(frame.shape[1] * SIZE / frame.shape[0]), SIZE))
        if best >= 0:
            cv2.putText(view, self.names[best], (15, 55), cv2.FONT_HERSHEY_SIMPLEX, 1.5, (0, 0, 0), 6, cv2.LINE_AA)
            cv2.putText(view, self.names[best], (15, 55), cv2.FONT_HERSHEY_SIMPLEX, 1.5, (80, 255, 120), 3, cv2.LINE_AA)
        return np.hstack([view, self.panel(SIZE, probs, sims, best)])


class TrackDemo(Demo):
    title = "Tracking by feature matching"
    lines = ["Pause, drag a box around an object, resume.",
             "Patches more like the box than the background = the object. No tracker training."]
    keys = "Space  pause / resume     Drag  select object     C  clear"
    bg, accent = (248, 232, 240), (140, 40, 110)

    def __init__(self, src):
        super().__init__(src)
        self.paused, self.img, self.f = False, None, None
        self.fg = self.bg_proto = None
        self.start = self.cur = self.done = None

    def enter(self):
        self.start = self.done = None

    def mouse(self, event, x, y, inside):
        x = min(x, SIZE - 1)  # left panel only
        if event == cv2.EVENT_LBUTTONDOWN and inside:
            self.start = self.cur = (x, y)
        elif event == cv2.EVENT_MOUSEMOVE and self.start is not None:
            self.cur = (x, y)
        elif event == cv2.EVENT_LBUTTONUP and self.start is not None:
            self.done = (self.start, (x, y))
            self.start = None

    def key(self, k):
        if k == ord(" "):
            self.paused = not self.paused
        elif k == ord("c"):
            self.fg = self.bg_proto = None

    @staticmethod
    def box_to_mask(p0, p1):
        x0, x1 = sorted((p0[0], p1[0]))
        y0, y1 = sorted((p0[1], p1[1]))
        c = np.arange(GRID) * PATCH + PATCH // 2
        cx, cy = np.meshgrid(c, c)
        return torch.from_numpy(((cx >= x0) & (cx <= x1) & (cy >= y0) & (cy <= y1)).reshape(-1))

    @staticmethod
    def locate(score):
        if score.max() <= 0:
            return None
        _, labels = cv2.connectedComponents((score > 0).astype(np.uint8), connectivity=8)
        by, bx = np.unravel_index(score.argmax(), score.shape)
        ys, xs = np.nonzero(labels == labels[by, bx])
        return (int(xs.min()) * PATCH, int(ys.min()) * PATCH, (int(xs.max()) + 1) * PATCH, (int(ys.max()) + 1) * PATCH)

    def frame(self):
        if not self.paused or self.img is None:
            frame = self.src.read()
            if frame is None:
                return placeholder("no camera / video")
            self.img = cv2.resize(frame, (SIZE, SIZE))
            self.f = F.normalize(DINO(frame)[1], dim=-1)
        img, f = self.img, self.f

        if self.done is not None:
            p0, p1 = self.done
            self.done = None
            m = self.box_to_mask(p0, p1).to(f.device)
            if m.any() and (~m).any():
                self.fg = F.normalize(f[m].mean(0), dim=-1)
                self.bg_proto = F.normalize(f[~m].mean(0), dim=-1)

        left, right = img.copy(), img.copy()
        if self.fg is not None:
            score = ((f @ self.fg) - (f @ self.bg_proto)).reshape(GRID, GRID).cpu().numpy()
            box = self.locate(score)
            if box is not None:
                cv2.rectangle(left, box[:2], box[2:], (0, 255, 0), 2)
            else:
                cv2.putText(left, "lost", (8, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 255), 2, cv2.LINE_AA)
            right = heat_overlay(img, np.clip(score / (np.abs(score).max() + 1e-6) * 0.5 + 0.5, 0, 1))
        if self.start is not None:
            cv2.rectangle(left, self.start, self.cur, (0, 200, 255), 2)
        if self.paused:
            cv2.putText(left, "PAUSED - drag a box", (8, SIZE - 14), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 4, cv2.LINE_AA)
            cv2.putText(left, "PAUSED - drag a box", (8, SIZE - 14), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 200, 255), 2, cv2.LINE_AA)
        return np.hstack([left, right])


# ----------------------------------------------------------------------------- presenter
class Presenter:
    def __init__(self, demos, start, W, H):
        self.demos, self.cur, self.W, self.H = demos, start, W, H
        self.chromes = [self.build_chrome(i) for i in range(len(demos))]
        self.map = None
        self.fullscreen = True

    def build_chrome(self, i):
        d, W, H = self.demos[i], self.W, self.H
        img = np.full((H, W, 3), d.bg, np.uint8)
        t_px, e_px, k_px, s_px = int(H * 0.058), int(H * 0.03), int(H * 0.026), int(H * 0.019)
        dark, mid, light = (35, 35, 35), (70, 70, 70), (125, 125, 125)

        # progress dots at the very top
        n, r, gap = len(self.demos), max(4, H // 140), max(18, H // 45)
        y_dots = int(H * 0.03)
        for j in range(n):
            cx = W // 2 + (j - (n - 1) / 2) * gap
            if j == i:
                cv2.circle(img, (int(cx), y_dots), r + 2, d.accent, -1, cv2.LINE_AA)
            else:
                cv2.circle(img, (int(cx), y_dots), r, (190, 190, 190), -1, cv2.LINE_AA)

        items = []
        y = y_dots + int(H * 0.025)
        items.append((f"{i + 1}.  {d.title}", W // 2, y, t_px, d.accent, True, True))
        y += int(t_px * 1.45)
        for line in d.lines:
            items.append((line, W // 2, y, e_px, dark, False, True))
            y += int(e_px * 1.45)
        top = y + int(H * 0.015)

        y_nav = H - int(s_px * 1.9)
        y_keys = y_nav - int(k_px * 1.7)
        items.append((d.keys, W // 2, y_keys, k_px, mid, True, True))
        items.append(("← / →  switch demo   ·   F  fullscreen   ·   Q  quit",
                      W // 2, y_nav, s_px, light, False, True))
        img = draw_texts(img, items)
        bottom = y_keys - int(H * 0.02)
        margin = int(W * 0.03)
        return img, (margin, top, W - margin, bottom)

    def compose(self, content):
        chrome, (x0, y0, x1, y1) = self.chromes[self.cur]
        h, w = content.shape[:2]
        s = min((x1 - x0) / w, (y1 - y0) / h)
        nw, nh = int(w * s), int(h * s)
        ox, oy = x0 + (x1 - x0 - nw) // 2, y0 + (y1 - y0 - nh) // 2
        out = chrome.copy()
        out[oy:oy + nh, ox:ox + nw] = cv2.resize(content, (nw, nh), interpolation=cv2.INTER_LINEAR)
        cv2.rectangle(out, (ox - 2, oy - 2), (ox + nw + 1, oy + nh + 1), self.demos[self.cur].accent, 2)
        self.map = (ox, oy, s, w, h)
        return out

    def on_mouse(self, event, x, y, flags, _):
        if self.map is None:
            return
        ox, oy, s, w, h = self.map
        cx, cy = int((x - ox) / s), int((y - oy) / s)
        inside = 0 <= cx < w and 0 <= cy < h
        self.demos[self.cur].mouse(event, min(max(cx, 0), w - 1), min(max(cy, 0), h - 1), inside)

    def switch(self, idx):
        self.cur = idx % len(self.demos)
        self.map = None
        self.demos[self.cur].enter()

    def loop(self):
        cv2.setMouseCallback(WIN, self.on_mouse)
        self.demos[self.cur].enter()
        while True:
            demo = self.demos[self.cur]
            cv2.imshow(WIN, self.compose(demo.frame()))
            k = cv2.waitKeyEx(demo.wait)
            if cv2.getWindowProperty(WIN, cv2.WND_PROP_VISIBLE) < 1:
                break
            if k == -1:
                continue
            if k in (ord("q"), ord("Q"), 27):
                break
            if k in K_NEXT:
                self.switch(self.cur + 1)
            elif k in K_PREV:
                self.switch(self.cur - 1)
            elif k in K_FKEYS:
                self.switch(K_FKEYS[k])
            elif k in (ord("f"), ord("F")):
                self.fullscreen = not self.fullscreen
                cv2.setWindowProperty(WIN, cv2.WND_PROP_FULLSCREEN,
                                      cv2.WINDOW_FULLSCREEN if self.fullscreen else cv2.WINDOW_NORMAL)
            elif 0 <= k < 256:
                demo.key(ord(chr(k).lower()) if chr(k).isalpha() else k)


ORDER = ["pca", "sim", "corr", "fewshot", "track"]


def camera_gate(cam, W, H):
    """Show the live webcam until the user clicks or presses Enter/Space. Returns False on quit."""
    clicked = []
    cv2.setMouseCallback(WIN, lambda e, *_: clicked.append(1) if e == cv2.EVENT_LBUTTONDOWN else None)
    header = draw_texts(np.full((H, W, 3), 245, np.uint8), [
        ("Camera check", W // 2, int(H * 0.04), int(H * 0.05), (60, 60, 60), True, True),
        ("Click or press Enter to load DINOv3   ·   Q  quit",
         W // 2, H - int(H * 0.07), int(H * 0.028), (110, 110, 110), False, True)])
    top, bottom = int(H * 0.13), H - int(H * 0.1)
    while True:
        frame = cam.read()
        if frame is None:
            frame = placeholder("no camera - check the connection / --camera index", 960, 540)
        h, w = frame.shape[:2]
        s = min(W * 0.94 / w, (bottom - top) / h)
        nw, nh = int(w * s), int(h * s)
        ox, oy = (W - nw) // 2, top + (bottom - top - nh) // 2
        out = header.copy()
        out[oy:oy + nh, ox:ox + nw] = cv2.resize(frame, (nw, nh))
        cv2.imshow(WIN, out)
        k = cv2.waitKeyEx(1)
        if cv2.getWindowProperty(WIN, cv2.WND_PROP_VISIBLE) < 1 or k in (ord("q"), ord("Q"), 27):
            return False
        if clicked or k in (13, 32):
            return True


def run(start="pca", pair=None, pca_image=None, sim_image=None, video=None, classes=None, camera=0):
    global DINO
    W, H = screen_size()
    cv2.namedWindow(WIN, cv2.WINDOW_NORMAL)
    cv2.setWindowProperty(WIN, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)

    # 1) open the webcam first and wait for the user to confirm it works
    cam = Camera(camera)
    if not camera_gate(cam, W, H):
        cam.release()
        cv2.destroyAllWindows()
        return

    # 2) then load torch + DINOv3 and everything else
    loading = draw_texts(np.full((H, W, 3), 245, np.uint8), [
        ("Loading DINOv3 ...", W // 2, H // 2 - H // 20, int(H * 0.05), (60, 60, 60), True, True)])
    cv2.imshow(WIN, loading)
    cv2.waitKey(1)

    load_torch()
    DINO = Dino()
    pair = pair or [os.path.join(HERE, "cat.jpg"), os.path.join(HERE, "dog.jpg")]
    sources = [cam]
    pca_src = StillImage(pca_image) if pca_image else cam
    sim_src = StillImage(sim_image) if sim_image else cam
    track_src = VideoFile(video) if video else cam
    sources += [s for s in (pca_src, sim_src, track_src) if s is not cam]
    demos = [PCADemo(pca_src), SimilarityDemo(sim_src), CorrespondenceDemo(pair),
             FewShotDemo(cam, classes), TrackDemo(track_src)]

    # warm-up: run the model once, pre-encode the image pair
    DINO(np.zeros((SIZE, SIZE, 3), np.uint8))
    demos[2].enter()

    try:
        Presenter(demos, ORDER.index(start), W, H).loop()
    finally:
        for s in sources:
            s.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="All DINOv3 demos in one fullscreen window.")
    ap.add_argument("--start", choices=ORDER, default="pca")
    ap.add_argument("--pair", nargs=2, metavar=("A", "B"))
    ap.add_argument("--pca-image")
    ap.add_argument("--sim-image")
    ap.add_argument("--video")
    ap.add_argument("--classes", nargs="+")
    ap.add_argument("--camera", type=int, default=0)
    a = ap.parse_args()
    run(a.start, a.pair, a.pca_image, a.sim_image, a.video, a.classes, a.camera)
