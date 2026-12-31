# Everything Is a Toilet Seat: an adversarial sticker for ResNet-34

One small round decal, trained so that an ImageNet classifier answers **"toilet seat"** for photos of dogs, bikes and burritos.

**[Try the interactive demo →](https://lindsaygross.me/adversarial_attack/)** Drag the sticker around real photos and watch the model's answer change, or take a photo on your phone and try it on that. Your photo is classified in the browser and never uploaded.

[![The demo: a sticker on a photo of a cat, and ResNet-34 answering "toilet seat"](docs/img/og.png)](https://lindsaygross.me/adversarial_attack/)

## Result

Share of 500 held-out ImageNet images where "toilet seat" becomes ResNet-34's top prediction, averaged over 4 random positions and rotations (up to ±25°) per image:

| Sticker diameter | Share of image area | Fooled (top-1) | Target in top-5 | Blank decal, top-1 |
|---|---|---|---|---|
| 48 px | 4% | 0.6% | 5.5% | 0.0% |
| 56 px | 5% | 12.9% | 33.5% | 0.0% |
| 64 px | 6% | 36.8% | 70.7% | 0.0% |
| 72 px | 8% | 59.0% | 89.5% | 0.0% |
| **80 px** | **10%** | **75.7%** | **96.9%** | 0.1% |
| 88 px | 12% | 84.3% | 98.8% | 0.1% |
| 96 px | 14% | 87.2% | 99.2% | 0.0% |

The blank decal is the control: the same round shape, rim and banner with a flat grey texture. It does nothing, so the effect comes from the trained pixels. 48 px is smaller than anything the sticker saw in training (56 to 96 px). Without a sticker, the model's top-5 error on this dataset is 4.4%.

Full numbers, including the training curve, are in [`patch_designs/results.json`](patch_designs/results.json).

## How it works

This is the adversarial patch attack from [Brown et al. (2017)](https://arxiv.org/abs/1712.09665). The classifier stays frozen. The only thing that learns is an 80 × 80 pixel texture.

1. The texture is placed inside a fixed decal design: a round outline, a dark rim and a "SEAT RESERVED" banner.
2. On each step the decal is pasted onto a batch of photos at a random position, size and rotation, using a differentiable affine warp.
3. The loss is cross-entropy against the target class. Gradients flow back through the model and the paste operation into the texture.

Because the design is part of the forward pass, the attack learns to work with the banner covering part of it. The sticker that gets evaluated is the one that would be printed.

| Trained texture | What the model sees | Print version |
|---|---|---|
| <img src="patch_designs/seat_reserved_raw.png" width="160" alt="Raw 80 by 80 trained texture"> | <img src="patch_designs/seat_reserved_model_view.png" width="160" alt="Texture inside the round decal at model resolution"> | <img src="patch_designs/seat_reserved.png" width="160" alt="High resolution decal with a crisp banner"> |

## Run it

```bash
pip install -r requirements.txt
```

Evaluate the sticker in this repo (downloads the 50 MB dataset and the ResNet-34 weights on first run):

```bash
python patch_attack.py eval
```

Train a new one from scratch (about 30 minutes on a 4-core CPU, a few minutes on a GPU):

```bash
python patch_attack.py train --epochs 6
```

Rebuild the data behind the demo page:

```bash
python build_demo.py
```

Rebuild the in-browser model used by "Try your own photo" (an 8-bit ONNX copy of the same ResNet-34, 22 MB instead of 87 MB). The script also checks that the smaller copy is fooled as often as the original: 71.7% against 72.5% at 80 px on the held-out images.

```bash
pip install onnx onnxruntime
python export_onnx.py
```

Or open the walkthrough notebook: [`adversarial_patch.ipynb`](adversarial_patch.ipynb) · [Open in Colab](https://colab.research.google.com/github/lindsaygross/adversarial_attack/blob/main/adversarial_patch.ipynb)

## What's here

| Path | What it is |
|---|---|
| `patch_attack.py` | The attack: sticker design, differentiable placement, training, evaluation, export |
| `build_demo.py` | Runs the model over every sticker position on the demo photos and writes `docs/data/demo.json` |
| `adversarial_patch.ipynb` | A short, executed walkthrough of the attack |
| `patch_designs/` | The trained sticker (`.pt` and `.png`) and `results.json` |
| `export_onnx.py` | Exports and quantises the classifier to `docs/model/` for the live mode, and compares it with the original |
| `docs/` | The demo site, served by GitHub Pages. `docs/vendor/` holds [ONNX Runtime Web](https://onnxruntime.ai/) 1.31.1 (MIT) |

## What this does not show

- **White-box, one model.** Training needs ResNet-34's gradients. Transfer to other architectures is not tested.
- **Digital only.** The sticker is pasted into the image tensor. Nothing here measures a printed sticker under real lighting and a real camera.
- **It depends on the photo.** On the eight demo photos, which are not from ImageNet, the sticker wins at anywhere from 13% to 70% of placements. The demo shows the failures as well as the hits.

## Credits

Built on [UvA Deep Learning Tutorial 10: Adversarial Attacks](https://uvadlc-notebooks.readthedocs.io/en/latest/tutorial_notebooks/tutorial10/Adversarial_Attacks.html) by Phillip Lippe, as adapted by Dr. Brinnae Bent for *Emerging Trends in Explainable AI* at Duke University. The dataset is the tutorial's 5,000-image ImageNet subset. Demo photos are from [Pexels](https://www.pexels.com/license/), linked individually on the demo page. The live mode runs on [ONNX Runtime Web](https://github.com/microsoft/onnxruntime) (MIT License, Microsoft). AI coding assistants helped with parts of the implementation.
