# DINOv3 Live Demos

A set of interactive, live demos showing what **DINOv3** (Meta's self-supervised Vision Transformer) learns, all without any labels or training. Everything runs in **one fullscreen window**: the model and webcam load once, and you switch between demos instantly. It was built for presenting in class.

Model used: [`facebook/dinov3-vits16-pretrain-lvd1689m`](https://huggingface.co/facebook/dinov3-vits16-pretrain-lvd1689m), the smallest DINOv3 (ViT-S/16, 21M params). Images are resized to 448×448, which gives a 28×28 grid of 784 patch features.

## The demos

| # | Demo | What it shows | Controls |
|---|------|---------------|----------|
| 1 | **What DINOv3 sees** (PCA) | Every 16×16 patch becomes a feature vector. PCA reduces it to 3 numbers, shown as RGB. The same colour means similar features, so object parts group together without any labels. | `R` refit colours |
| 2 | **Patch similarity** | Click a point (e.g. your eye) and every patch is coloured by how similar it is to that one. The other eye lights up too: DINO learned *parts*, not pixels. | Click to pick a point, `C` clear |
| 3 | **Matching parts across images** (correspondence) | Click a part in one image and a line goes to the most similar patch in the other image. Ears match ears and eyes match eyes, even across different animals (default `cat.jpg` ↔ `dog.jpg`). | Click to match, `M` auto-match, `H` heatmap, `C` clear |
| 4 | **Few-shot classifier** | Show an object and press `1`–`9` to save it as an example of that class. Each frame gets the class whose average CLS embedding is most similar. There is no training at all. | `1`–`9` add example, `C` clear all |
| 5 | **Tracking by feature matching** | Pause, drag a box around an object, then resume. Patches that look more like the box than like the background are treated as the object. No tracker was trained. | `Space` pause/resume, drag to select, `C` clear |

**Global keys:** `←`/`→`, `PgUp`/`PgDn` (works with a presentation clicker), `Tab` or `F1`–`F5` switch demos. `F` toggles fullscreen and `Q`/`Esc` quits.

## Files

| File | Purpose |
|------|---------|
| `DINO_demos.py` | Main app: all 5 demos in one fullscreen presenter (webcam). |
| `DINO_demos2.py` | The same demos, but the camera is a phone running the **IP Webcam** Android app (MJPEG stream over Wi-Fi). |
| `DINO_PCA.py`, `DINO_similarity.py`, `DINO_corespondence.py`, `DINO_fewshot.py`, `DINO_track.py` | Small shortcuts that open the presenter directly on one demo. |
| `cat.jpg`, `dog.jpg` | Default image pair for the correspondence demo. |

## Setup

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate    Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
```

For a CUDA GPU, install the matching PyTorch build from [pytorch.org](https://pytorch.org/get-started/locally/) first. The demos also run on CPU, just more slowly.

**DINOv3 weights are gated.** Accept the license on the [model page](https://huggingface.co/facebook/dinov3-vits16-pretrain-lvd1689m), then log in:

```bash
hf auth login
```

## Usage

```bash
# all demos, starting with PCA, using webcam 0
python DINO_demos.py

# start on correspondence, with named few-shot classes
python DINO_demos.py --start corr --classes mug phone hand empty

# use still images or a video instead of the webcam
python DINO_demos.py --pca-image photo.jpg --sim-image photo.jpg
python DINO_demos.py --pair a.jpg b.jpg --video clip.mp4

# open a single demo directly
python DINO_PCA.py [image]
python DINO_similarity.py [image]
python DINO_corespondence.py [a.jpg b.jpg]
python DINO_fewshot.py [class names...]
python DINO_track.py [video.mp4]
```

`DINO_demos.py` options:

| Option | Description |
|--------|-------------|
| `--start {pca,sim,corr,fewshot,track}` | Demo to open first |
| `--pair A B` | Images for the correspondence demo (default `cat.jpg dog.jpg`) |
| `--pca-image IMG`, `--sim-image IMG` | Use a still image instead of the webcam |
| `--video VIDEO` | Use a video file for the tracking demo |
| `--classes NAME ...` | Class names for the few-shot demo (keys 1, 2, 3, ...) |
| `--camera N` | Webcam index (default 0) |

### Phone as the camera (`DINO_demos2.py`)

1. Install **IP Webcam** on your Android phone and tap *Start server*.
2. Put the phone and the PC on the same network.
3. Run the script with the address the app shows:

```bash
python DINO_demos2.py --url http://192.168.1.23:8080
python DINO_demos2.py --url https://192.168.1.23:8080 --user me --password secret --rotate none
```

It reads `<url>/video` (MJPEG) and falls back to polling `<url>/shot.jpg`. Self-signed HTTPS certificates are accepted. `--rotate {ccw,cw,180,none}` fixes the phone orientation (default `ccw`). All `DINO_demos.py` options work here too.

## How it works (short)

- One forward pass gives a **CLS token** (a global image embedding) plus **patch tokens** (one per 16×16 patch). Register tokens are skipped.
- **PCA / similarity / correspondence / tracking** use cosine similarity or PCA on the patch tokens.
- **Few-shot** averages the CLS embeddings of each class into a prototype and picks the nearest prototype.
- On CUDA, inference runs under fp16 autocast.
