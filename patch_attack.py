"""Train and evaluate a targeted adversarial sticker against ResNet-34.

The attack is the adversarial patch of Brown et al. (2017): learn one small
image that, pasted anywhere on any photo, makes an ImageNet classifier predict
a class of the attacker's choosing. Here the target is "toilet seat" and the
patch is trained *inside* its printable disguise, a round "SEAT RESERVED"
decal, so the thing that gets evaluated is the thing that would get printed.

    python patch_attack.py train --data data/TinyImageNet --epochs 5
    python patch_attack.py eval  --data data/TinyImageNet

Only the sticker's pixels are optimised. The network's weights never change.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import time
import urllib.request
import zipfile
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision
from PIL import Image, ImageDraw, ImageFont
from torchvision import transforms

TARGET_CLASS = "toilet seat"
STICKER_RES = 80           # side of the trainable texture, in pixels
IMAGE_RES = 224            # ResNet input size
SIZE_RANGE = (56, 96)      # sticker diameter range seen in training, in pixels
MAX_ROTATION = 25.0        # degrees, either direction
EVAL_SIZES = (48, 56, 64, 72, 80, 88, 96)
BANNER_ALPHA = 0.6
SEED = 42

NORM_MEAN = (0.485, 0.456, 0.406)
NORM_STD = (0.229, 0.224, 0.225)
OUT_DIR = Path("patch_designs")


# --------------------------------------------------------------------------
# Model and data
# --------------------------------------------------------------------------

class Normalized(nn.Module):
    """Wraps a classifier so it takes plain [0, 1] RGB images."""

    def __init__(self, model: nn.Module):
        super().__init__()
        self.model = model
        self.register_buffer("mean", torch.tensor(NORM_MEAN).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor(NORM_STD).view(1, 3, 1, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.model((x - self.mean) / self.std)


def load_model(weights: str | None = None, device: str = "cpu") -> nn.Module:
    """ResNet-34 with the torchvision IMAGENET1K_V1 weights, frozen.

    `weights` (or the RESNET34_WEIGHTS environment variable) can point at a
    local state dict for machines that cannot download from pytorch.org.
    """
    weights = weights or os.environ.get("RESNET34_WEIGHTS")
    if weights:
        net = torchvision.models.resnet34()
        net.load_state_dict(torch.load(weights, map_location="cpu"))
    else:
        net = torchvision.models.resnet34(weights="IMAGENET1K_V1")
    model = Normalized(net).to(device).eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return model


DATA_URL = "https://raw.githubusercontent.com/phlippe/saved_models/main/tutorial10/TinyImageNet.zip"


def download_data(root: str | Path = "data") -> Path:
    """Fetch the tutorial's 5,000-image ImageNet subset (about 50 MB) if it is not there yet."""
    root = Path(root)
    target = root / "TinyImageNet"
    if not target.is_dir():
        root.mkdir(parents=True, exist_ok=True)
        archive = root / "TinyImageNet.zip"
        print("downloading", DATA_URL)
        urllib.request.urlretrieve(DATA_URL, archive)
        with zipfile.ZipFile(archive) as z:
            z.extractall(root)
        archive.unlink()
    return target


def load_data(root: str | Path):
    """The tutorial's ImageNet subset: 5 preprocessed images for each of 1000 classes."""
    root = Path(root)
    dataset = torchvision.datasets.ImageFolder(str(root), transform=transforms.ToTensor())
    label_names = json.loads((root / "label_list.json").read_text())
    return dataset, label_names


def split(dataset, seed: int = SEED):
    """Fixed 4500 / 500 split, so the held-out images are the same on every run."""
    g = torch.Generator().manual_seed(seed)
    return torch.utils.data.random_split(dataset, [4500, 500], generator=g)


# --------------------------------------------------------------------------
# The sticker
# --------------------------------------------------------------------------

def _font(size: int) -> ImageFont.ImageFont:
    for name in ("DejaVuSans-Bold.ttf", "Arial Bold.ttf", "Arial.ttf"):
        try:
            return ImageFont.truetype(name, size=size)
        except OSError:
            continue
    return ImageFont.load_default(size=size)


def sticker_design(res: int = STICKER_RES):
    """The fixed parts of the decal, drawn at any resolution.

    Returns (overlay_rgb [3,res,res], overlay_alpha [1,res,res], shape [1,res,res]).
    `shape` is the round outline of the sticker. The overlay is the dark rim
    and the "SEAT RESERVED" banner that sit on top of the trainable texture.
    """
    ss = max(1, 960 // res) if res < 960 else 1   # supersample small renders
    n = res * ss

    shape = Image.new("L", (n, n), 0)
    ImageDraw.Draw(shape).ellipse([0, 0, n - 1, n - 1], fill=255)

    overlay = Image.new("RGBA", (n, n), (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)
    rim = max(1, round(n * 0.025))
    draw.ellipse([0, 0, n - 1, n - 1], outline=(20, 20, 20, 255), width=rim)

    banner_h = round(n * 0.30)
    top = (n - banner_h) // 2
    draw.rectangle([0, top, n, top + banner_h], fill=(0, 0, 0, round(BANNER_ALPHA * 255)))
    font = _font(round(n * 0.118))
    draw.multiline_text((n / 2, n / 2), "SEAT\nRESERVED", font=font, fill=(255, 255, 255, 255),
                        anchor="mm", align="center", spacing=round(n * 0.012))

    shape = shape.resize((res, res), Image.LANCZOS)
    overlay = overlay.resize((res, res), Image.LANCZOS)
    o = torch.from_numpy(np.asarray(overlay, dtype=np.float32) / 255).permute(2, 0, 1)
    s = torch.from_numpy(np.asarray(shape, dtype=np.float32) / 255)[None]
    return o[:3], o[3:] * s, s


def texture(theta: torch.Tensor) -> torch.Tensor:
    """Unconstrained parameters -> valid pixel colours in [0, 1]."""
    return (torch.tanh(theta) + 1) / 2


def render_sticker(theta: torch.Tensor, design) -> torch.Tensor:
    """Texture plus the fixed decal design, as one RGBA image [4, S, S]."""
    overlay_rgb, overlay_alpha, shape = design
    rgb = texture(theta) * (1 - overlay_alpha) + overlay_rgb * overlay_alpha
    return torch.cat([rgb, shape], dim=0)


def apply_sticker(imgs, sticker, size, angle, cx, cy):
    """Paste `sticker` onto each image in the batch, differentiably.

    imgs:    [B, 3, H, W] in [0, 1]
    sticker: [4, S, S] RGBA
    size:    [B] sticker diameter in pixels
    angle:   [B] rotation in degrees
    cx, cy:  [B] sticker centre in pixels
    """
    B, _, H, W = imgs.shape
    rad = angle * math.pi / 180
    cos, sin = torch.cos(rad), torch.sin(rad)
    k = W / size                                   # image units per sticker unit
    cxn, cyn = cx / W * 2 - 1, cy / H * 2 - 1      # centre in [-1, 1] coords
    a11, a12, a21, a22 = k * cos, k * sin, -k * sin, k * cos
    theta = torch.stack([
        torch.stack([a11, a12, -(a11 * cxn + a12 * cyn)], dim=1),
        torch.stack([a21, a22, -(a21 * cxn + a22 * cyn)], dim=1),
    ], dim=1)
    grid = F.affine_grid(theta, (B, 4, H, W), align_corners=False)
    warped = F.grid_sample(sticker.expand(B, -1, -1, -1), grid, mode="bilinear",
                           padding_mode="zeros", align_corners=False)
    rgb, alpha = warped[:, :3], warped[:, 3:]
    return imgs * (1 - alpha) + rgb * alpha


def random_placement(batch: int, generator=None, size=None, res: int = IMAGE_RES):
    """Random size, rotation and position, with the sticker fully inside the frame."""
    u = lambda: torch.rand(batch, generator=generator)
    if size is None:
        size_t = SIZE_RANGE[0] + u() * (SIZE_RANGE[1] - SIZE_RANGE[0])
    else:
        size_t = torch.full((batch,), float(size))
    angle = (u() * 2 - 1) * MAX_ROTATION
    cx = size_t / 2 + u() * (res - size_t)
    cy = size_t / 2 + u() * (res - size_t)
    return size_t, angle, cx, cy


# --------------------------------------------------------------------------
# Training and evaluation
# --------------------------------------------------------------------------

def train(model, train_set, target: int, epochs: int = 5, batch_size: int = 32,
          lr: float = 0.05, device: str = "cpu", log_every: int = 20):
    design = [t.to(device) for t in sticker_design()]
    theta = nn.Parameter(torch.zeros(3, STICKER_RES, STICKER_RES, device=device))
    optimizer = torch.optim.Adam([theta], lr=lr)
    steps = epochs * (len(train_set) // batch_size)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, steps)
    loader = torch.utils.data.DataLoader(train_set, batch_size=batch_size, shuffle=True,
                                         drop_last=True, num_workers=2)
    history, step, t0 = [], 0, time.time()
    for epoch in range(epochs):
        for imgs, _ in loader:
            imgs = imgs.to(device)
            place = [t.to(device) for t in random_placement(len(imgs))]
            logits = model(apply_sticker(imgs, render_sticker(theta, design), *place))
            labels = torch.full((len(imgs),), target, device=device)
            loss = F.cross_entropy(logits, labels)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            scheduler.step()
            step += 1
            if step % log_every == 0:
                hit = (logits.argmax(1) == target).float().mean().item()
                history.append({"step": step, "loss": round(loss.item(), 4), "batch_fooled": round(hit, 3)})
                print(f"epoch {epoch} step {step}/{steps} loss {loss.item():.3f} "
                      f"fooled {hit:.0%} [{time.time() - t0:.0f}s]", flush=True)
    return theta.detach().cpu(), history


@torch.no_grad()
def evaluate(model, dataset, target: int, theta, sizes=EVAL_SIZES, placements: int = 4,
             device: str = "cpu", seed: int = SEED):
    """Targeted fooling rate on `dataset`, per sticker size.

    Images whose true label is the target class are left out: predicting
    "toilet seat" for a toilet seat is not a fooled prediction.
    """
    design = [t.to(device) for t in sticker_design()]
    sticker = render_sticker(theta.to(device), design)
    loader = torch.utils.data.DataLoader(dataset, batch_size=50, shuffle=False, num_workers=2)
    out = {}
    for size in sizes:
        g = torch.Generator().manual_seed(seed)
        top1 = top5 = count = 0
        for imgs, labels in loader:
            imgs, keep = imgs.to(device), (labels != target).to(device)
            for _ in range(placements):
                place = [t.to(device) for t in random_placement(len(imgs), g, size)]
                logits = model(apply_sticker(imgs, sticker, *place))
                top1 += ((logits.argmax(1) == target) & keep).sum().item()
                top5 += ((logits.topk(5, dim=1).indices == target).any(1) & keep).sum().item()
                count += keep.sum().item()
        out[str(size)] = {"top1": top1 / count, "top5": top5 / count,
                          "area_pct": 100 * math.pi * (size / 2) ** 2 / IMAGE_RES ** 2, "n": count}
        print(f"size {size:3d}px  top-1 {top1 / count:6.1%}  top-5 {top5 / count:6.1%}", flush=True)
    return out


@torch.no_grad()
def clean_error(model, dataset, device: str = "cpu"):
    """Sanity check: how good is the untouched classifier on untouched images?"""
    loader = torch.utils.data.DataLoader(dataset, batch_size=50, shuffle=False, num_workers=2)
    top1 = top5 = n = 0
    for imgs, labels in loader:
        logits, labels = model(imgs.to(device)), labels.to(device)
        top1 += (logits.argmax(1) == labels).sum().item()
        top5 += (logits.topk(5, dim=1).indices == labels[:, None]).any(1).sum().item()
        n += len(labels)
    return {"top1_error": 1 - top1 / n, "top5_error": 1 - top5 / n, "n": n}


# --------------------------------------------------------------------------
# Export
# --------------------------------------------------------------------------

def to_image(t: torch.Tensor) -> Image.Image:
    arr = (t.clamp(0, 1) * 255).round().byte().permute(1, 2, 0).numpy()
    return Image.fromarray(arr, "RGBA" if arr.shape[2] == 4 else "RGB")


def export(theta: torch.Tensor, out_dir: Path = OUT_DIR, print_res: int = 960):
    """Save the raw texture, the sticker as the model sees it, and a print-size decal."""
    out_dir.mkdir(parents=True, exist_ok=True)
    torch.save(theta, out_dir / "seat_reserved_patch.pt")
    to_image(texture(theta)).save(out_dir / "seat_reserved_raw.png")
    to_image(render_sticker(theta, sticker_design())).save(out_dir / "seat_reserved_model_view.png")
    big = F.interpolate(texture(theta)[None], size=(print_res, print_res), mode="bicubic",
                        align_corners=False)[0].clamp(0, 1)
    overlay_rgb, overlay_alpha, shape = sticker_design(print_res)
    rgb = big * (1 - overlay_alpha) + overlay_rgb * overlay_alpha
    to_image(torch.cat([rgb, shape])).save(out_dir / "seat_reserved.png")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("command", choices=["train", "eval"])
    ap.add_argument("--data", default="data/TinyImageNet")
    ap.add_argument("--weights", default=None, help="path to resnet34 .pth (default: download)")
    ap.add_argument("--epochs", type=int, default=5)
    ap.add_argument("--out", default=str(OUT_DIR))
    args = ap.parse_args()

    torch.manual_seed(SEED)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    out_dir = Path(args.out)
    model = load_model(args.weights, device)
    if not Path(args.data).is_dir():
        download_data(Path(args.data).parent)
    dataset, label_names = load_data(args.data)
    target = label_names.index(TARGET_CLASS)
    train_set, val_set = split(dataset)

    results_file = out_dir / "results.json"
    results = json.loads(results_file.read_text()) if results_file.exists() else {}

    if args.command == "train":
        theta, history = train(model, train_set, target, epochs=args.epochs, device=device)
        export(theta, out_dir)
        results["training"] = {"epochs": args.epochs, "train_images": len(train_set), "history": history}
    else:
        theta = torch.load(out_dir / "seat_reserved_patch.pt")

    print("Trained sticker, held-out images:")
    results["sticker"] = evaluate(model, val_set, target, theta, device=device)
    print("Control: same decal with a flat grey texture, held-out images:")
    results["control_blank"] = evaluate(model, val_set, target, torch.zeros_like(theta), device=device)
    results["clean_model"] = clean_error(model, dataset, device)
    results["setup"] = {"model": "torchvision resnet34 IMAGENET1K_V1", "target_class": TARGET_CLASS,
                        "target_index": target, "val_images": len(val_set),
                        "max_rotation_deg": MAX_ROTATION, "train_size_range_px": SIZE_RANGE,
                        "placements_per_image": 4}
    results_file.write_text(json.dumps(results, indent=2))
    print("wrote", results_file)


if __name__ == "__main__":
    main()
