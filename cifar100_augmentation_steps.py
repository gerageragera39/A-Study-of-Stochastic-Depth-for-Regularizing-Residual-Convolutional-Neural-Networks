"""
CIFAR-100 Augmentation Visualization
Saves an image after each augmentation step for presentation purposes.
"""

import os
import numpy as np
from PIL import Image, ImageDraw, ImageFont
import torchvision
import torchvision.transforms as transforms
import torchvision.transforms.functional as TF
import torch
import random

# ── Config ────────────────────────────────────────────────────────────────────
CIFAR100_MEAN = (0.5071, 0.4867, 0.4408)
CIFAR100_STD  = (0.2675, 0.2565, 0.2761)

OUTPUT_DIR   = "augmentation_steps"
IMAGE_INDEX  = 42          # which CIFAR-100 sample to use (change freely)
DISPLAY_SIZE = 256         # pixels to save each step at (upscaled for clarity)
RANDOM_SEED  = 7           # fix seed so crop/flip are reproducible

os.makedirs(OUTPUT_DIR, exist_ok=True)
random.seed(RANDOM_SEED)
torch.manual_seed(RANDOM_SEED)
np.random.seed(RANDOM_SEED)

# ── Load one sample from CIFAR-100 ────────────────────────────────────────────
print("Downloading / loading CIFAR-100 …")
dataset = torchvision.datasets.CIFAR100(
    root="./data", train=True, download=True, transform=None
)
img_pil, label = dataset[IMAGE_INDEX]          # PIL Image, 32×32
class_name = dataset.classes[label]
print(f"  Sample #{IMAGE_INDEX}: class = '{class_name}'  (label {label})")


def save_step(img, step_num: int, step_name: str, subtitle: str = ""):
    """
    Upscale *img* (PIL or tensor) to DISPLAY_SIZE and save with a label.
    Returns the saved path.
    """
    # ── convert to PIL ────────────────────────────────────────────────────────
    if isinstance(img, torch.Tensor):
        arr = img.numpy()
        if arr.ndim == 3:                       # C×H×W → H×W×C
            arr = arr.transpose(1, 2, 0)
        arr = np.clip(arr, 0.0, 1.0)
        pil = Image.fromarray((arr * 255).astype(np.uint8))
    else:
        pil = img.copy()

    # ── upscale with nearest-neighbour to keep pixel-art look ─────────────────
    pil = pil.resize((DISPLAY_SIZE, DISPLAY_SIZE), Image.NEAREST)

    # ── add label banner ──────────────────────────────────────────────────────
    BANNER = 56
    canvas = Image.new("RGB", (DISPLAY_SIZE, DISPLAY_SIZE + BANNER), (18, 18, 24))
    canvas.paste(pil, (0, 0))

    draw = ImageDraw.Draw(canvas)
    try:
        font_big  = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 15)
        font_small = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 11)
    except Exception:
        font_big = font_small = ImageFont.load_default()

    header = f"Step {step_num}: {step_name}"
    draw.text((8, DISPLAY_SIZE + 6),  header,   font=font_big,  fill=(230, 230, 240))
    if subtitle:
        draw.text((8, DISPLAY_SIZE + 28), subtitle, font=font_small, fill=(140, 140, 160))

    filename = f"step{step_num:02d}_{step_name.replace(' ', '_').replace('/', '-')}.png"
    path = os.path.join(OUTPUT_DIR, filename)
    canvas.save(path)
    print(f"  ✓  Saved: {path}")
    return path


# ══════════════════════════════════════════════════════════════════════════════
# STEP 0 – original image (straight from dataset, no changes)
# ══════════════════════════════════════════════════════════════════════════════
save_step(img_pil, 0, "Original",
          f"Raw CIFAR-100 sample  |  class: {class_name}  |  32×32 px")

# ══════════════════════════════════════════════════════════════════════════════
# STEP 1 – Resize to 32×32  (already 32×32 in CIFAR-100, shown for completeness)
# ══════════════════════════════════════════════════════════════════════════════
img_resized = img_pil.resize((32, 32), Image.BILINEAR)
save_step(img_resized, 1, "Resize 32x32",
          "transforms.Resize(32)  |  32×32 px  (native CIFAR-100 size)")

# ══════════════════════════════════════════════════════════════════════════════
# STEP 2 – RandomCrop(32, padding=4)
#   • pad the image by 4 px on every side  →  40×40
#   • randomly crop back to 32×32
# ══════════════════════════════════════════════════════════════════════════════
# Show the padded version first (optional sub-step)
img_padded = TF.pad(img_resized, padding=4, fill=0)   # 40×40, zero-pad
save_step(img_padded, 2, "Pad +4px (pre-crop)",
          "padding=4  →  40×40 px  |  zeros around border")

# Now apply the random crop
crop_transform = transforms.RandomCrop(32, padding=4)
# Re-apply padding inside the transform (standard behaviour)
img_cropped = crop_transform(img_resized)              # PIL 32×32
save_step(img_cropped, 3, "RandomCrop 32x32",
          "transforms.RandomCrop(32, padding=4)  |  random 32×32 window")

# ══════════════════════════════════════════════════════════════════════════════
# STEP 3 – RandomHorizontalFlip
# ══════════════════════════════════════════════════════════════════════════════
flip_transform = transforms.RandomHorizontalFlip(p=1.0)   # force flip to show effect
img_flipped = flip_transform(img_cropped)
save_step(img_flipped, 4, "RandomHorizontalFlip",
          "transforms.RandomHorizontalFlip()  |  p=0.5 (forced here for demo)")

# ══════════════════════════════════════════════════════════════════════════════
# STEP 4 – ToTensor  (PIL [0,255] → float tensor [0.0, 1.0], C×H×W)
# ══════════════════════════════════════════════════════════════════════════════
to_tensor = transforms.ToTensor()
img_tensor = to_tensor(img_flipped)                    # torch.Tensor [0,1]
save_step(img_tensor, 5, "ToTensor",
          "transforms.ToTensor()  |  [0,255] → [0.0, 1.0]  |  C×H×W float32")

# ══════════════════════════════════════════════════════════════════════════════
# STEP 5 – Normalize
#   pixel = (pixel - mean) / std  →  values roughly in [-2, 2]
#   We save a *visual* version by re-mapping back to [0,1] for display.
# ══════════════════════════════════════════════════════════════════════════════
normalize = transforms.Normalize(CIFAR100_MEAN, CIFAR100_STD)
img_normalized = normalize(img_tensor.clone())         # values ~[-2, 2]

# Rescale to [0,1] for display only
img_display = img_normalized.clone()
for c in range(3):
    mn, mx = img_display[c].min(), img_display[c].max()
    img_display[c] = (img_display[c] - mn) / (mx - mn + 1e-8)

save_step(img_display, 6, "Normalize",
          f"mean={CIFAR100_MEAN}  std={CIFAR100_STD}  |  displayed: rescaled to [0,1]")

# ══════════════════════════════════════════════════════════════════════════════
# BONUS – side-by-side summary strip
# ══════════════════════════════════════════════════════════════════════════════
steps = [
    (img_pil,      "0. Original"),
    (img_resized,  "1. Resize"),
    (img_padded,   "2. Pad +4px"),
    (img_cropped,  "3. RandomCrop"),
    (img_flipped,  "4. HFlip"),
    (img_tensor,   "5. ToTensor"),
    (img_display,  "6. Normalize"),
]

THUMB = 128
BANNER2 = 36
GAP = 6
COLS = len(steps)
strip_w = COLS * THUMB + (COLS + 1) * GAP
strip_h = THUMB + BANNER2 + 2 * GAP
strip = Image.new("RGB", (strip_w, strip_h), (18, 18, 24))
draw  = ImageDraw.Draw(strip)

try:
    font_label = ImageFont.truetype(
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 10)
except Exception:
    font_label = ImageFont.load_default()

for i, (img_s, lbl) in enumerate(steps):
    if isinstance(img_s, torch.Tensor):
        arr = img_s.numpy()
        if arr.ndim == 3:
            arr = arr.transpose(1, 2, 0)
        arr = np.clip(arr, 0.0, 1.0)
        thumb = Image.fromarray((arr * 255).astype(np.uint8))
    else:
        thumb = img_s.copy()

    thumb = thumb.resize((THUMB, THUMB), Image.NEAREST)
    x = GAP + i * (THUMB + GAP)
    strip.paste(thumb, (x, GAP))

    # label below
    draw.text((x + 2, GAP + THUMB + 4), lbl, font=font_label, fill=(200, 200, 215))

strip_path = os.path.join(OUTPUT_DIR, "00_summary_strip.png")
strip.save(strip_path)
print(f"\n  ✓  Summary strip saved: {strip_path}")

print(f"\nDone! All images are in  →  ./{OUTPUT_DIR}/")
