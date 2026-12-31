"""Precompute everything the interactive demo in docs/ needs.

The demo page is static, so it cannot run ResNet-34 itself. Instead this
script runs the real model on every photo in docs/img/ with the sticker at
every position on an 8-pixel grid, at three sizes and three rotations, and
stores the top predictions. The page looks those up as you drag the sticker.

    python build_demo.py --weights resnet34.pth

The photos are free-license images from Pexels, not ImageNet, so
none of them were seen while the sticker was trained.
"""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import numpy as np
import torch
from PIL import Image

import patch_attack as pa

DOCS = Path("docs")
SIZES = (64, 80, 96)
ANGLES = (-20, 0, 20)
STRIDE = 8
TOP_K = 3


def load_photo(path: Path) -> torch.Tensor:
    img = Image.open(path).convert("RGB").resize((pa.IMAGE_RES, pa.IMAGE_RES), Image.LANCZOS)
    return torch.from_numpy(np.asarray(img, dtype=np.float32) / 255).permute(2, 0, 1)


@torch.no_grad()
def sweep(model, photo, sticker, size, angle, batch=128):
    """Model output for the sticker at every grid position. Returns per-cell lists."""
    n = (pa.IMAGE_RES - size) // STRIDE + 1
    centres = torch.arange(n) * STRIDE + size / 2
    cy, cx = torch.meshgrid(centres, centres, indexing="ij")
    cx, cy = cx.flatten(), cy.flatten()
    target_p, top_idx, top_p = [], [], []
    for i in range(0, len(cx), batch):
        b = len(cx[i:i + batch])
        imgs = pa.apply_sticker(photo.expand(b, -1, -1, -1), sticker, torch.full((b,), float(size)),
                                torch.full((b,), float(angle)), cx[i:i + b], cy[i:i + b])
        probs = model(imgs).softmax(1)
        target_p.append(probs[:, TARGET])
        vals, idx = probs.topk(TOP_K, dim=1)
        top_idx.append(idx)
        top_p.append(vals)
    permille = lambda t: (torch.cat(t) * 1000).round().int().flatten().tolist()
    return {"n": n, "t": permille(target_p), "k": torch.cat(top_idx).flatten().tolist(), "p": permille(top_p)}


def main():
    global TARGET
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--weights", default=None)
    ap.add_argument("--labels", default="imagenet_classes.txt")
    args = ap.parse_args()

    labels = [line.strip() for line in Path(args.labels).read_text().splitlines() if line.strip()]
    TARGET = labels.index(pa.TARGET_CLASS)
    model = pa.load_model(args.weights)
    theta = torch.load(pa.OUT_DIR / "seat_reserved_patch.pt")
    sticker = pa.render_sticker(theta, pa.sticker_design())

    credits = json.loads((DOCS / "img" / "credits.json").read_text())
    images = []
    for c in credits:
        photo = load_photo(DOCS / "img" / c["file"])
        with torch.no_grad():
            vals, idx = model(photo[None]).softmax(1)[0].topk(5)
        entry = dict(c, clean=[[i, round(v * 1000)] for i, v in zip(idx.tolist(), vals.tolist())], grids={})
        fooled = total = 0
        for size in SIZES:
            entry["grids"][str(size)] = {}
            for angle in ANGLES:
                g = sweep(model, photo, sticker, size, angle)
                entry["grids"][str(size)][str(angle)] = g
                top1 = g["k"][::TOP_K]
                fooled += sum(k == TARGET for k in top1)
                total += len(top1)
        entry["fooled_pct"] = round(100 * fooled / total, 1)
        print(f'{c["file"]:28s} clean: {labels[idx[0]]} ({vals[0]:.0%})   fooled at {entry["fooled_pct"]}% of placements', flush=True)
        images.append(entry)

    data = {"target": TARGET, "sizes": SIZES, "angles": ANGLES, "stride": STRIDE, "res": pa.IMAGE_RES,
            "top_k": TOP_K, "labels": labels, "images": images}
    (DOCS / "data").mkdir(parents=True, exist_ok=True)
    (DOCS / "data" / "demo.json").write_text(json.dumps(data, separators=(",", ":")))
    shutil.copy(pa.OUT_DIR / "results.json", DOCS / "data" / "results.json")
    Image.open(pa.OUT_DIR / "seat_reserved.png").resize((320, 320), Image.LANCZOS).save(DOCS / "img" / "sticker.png", optimize=True)
    Image.open(pa.OUT_DIR / "seat_reserved_raw.png").resize((320, 320), Image.NEAREST).save(DOCS / "img" / "texture.png")
    # What the live "try your own photo" mode pastes onto the photo before running the model.
    shutil.copy(pa.OUT_DIR / "seat_reserved_model_view.png", DOCS / "img" / "sticker_model.png")
    print("wrote docs/data/demo.json")


if __name__ == "__main__":
    main()
