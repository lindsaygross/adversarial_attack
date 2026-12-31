"""Export the classifier for the demo's "try your own photo" mode.

The demo runs ResNet-34 in the visitor's browser with onnxruntime-web. To keep
the download phone-sized, the model is quantised to 8-bit integers (87 MB down
to 22 MB). This script exports it, quantises it, and then checks that the
smaller copy is fooled by the sticker about as often as the original.

    pip install onnx onnxruntime
    python export_onnx.py
"""

from __future__ import annotations

import argparse
import tempfile
from pathlib import Path

import onnxruntime as ort
import torch
from onnxruntime.quantization import CalibrationDataReader, QuantFormat, QuantType, quantize_static
from onnxruntime.quantization.shape_inference import quant_pre_process

import patch_attack as pa

OUT = Path("docs/model/resnet34_int8.onnx")


class Calibration(CalibrationDataReader):
    """320 training images, half of them with the sticker on, to set the 8-bit ranges."""

    def __init__(self, train_set, sticker):
        self.train_set, self.sticker = train_set, sticker
        self.starts = iter(range(0, 320, 16))
        self.g = torch.Generator().manual_seed(0)

    def get_next(self):
        i = next(self.starts, None)
        if i is None:
            return None
        x = torch.stack([self.train_set[j][0] for j in range(i, i + 16)])
        x[:8] = pa.apply_sticker(x[:8], self.sticker, *pa.random_placement(8, self.g))
        return {"image": x.numpy()}


def fooling_rate(path, val_set, sticker, target, size):
    session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    g = torch.Generator().manual_seed(pa.SEED)
    hit = n = 0
    for i in range(0, len(val_set), 50):
        items = [val_set[j] for j in range(i, min(i + 50, len(val_set)))]
        x = torch.stack([it[0] for it in items])
        y = torch.tensor([it[1] for it in items])
        x = pa.apply_sticker(x, sticker, *pa.random_placement(len(x), g, size))
        pred = torch.from_numpy(session.run(None, {"image": x.numpy()})[0]).argmax(1)
        hit += ((pred == target) & (y != target)).sum().item()
        n += (y != target).sum().item()
    return hit / n


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--data", default="data/TinyImageNet")
    ap.add_argument("--weights", default=None)
    args = ap.parse_args()

    model = pa.load_model(args.weights)
    dataset, label_names = pa.load_data(pa.download_data(Path(args.data).parent))
    train_set, val_set = pa.split(dataset)
    target = label_names.index(pa.TARGET_CLASS)
    sticker = pa.render_sticker(torch.load(pa.OUT_DIR / "seat_reserved_patch.pt"), pa.sticker_design())

    OUT.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        full, prepared = Path(tmp) / "resnet34.onnx", Path(tmp) / "prepared.onnx"
        torch.onnx.export(model, torch.rand(1, 3, pa.IMAGE_RES, pa.IMAGE_RES), str(full),
                          input_names=["image"], output_names=["logits"], opset_version=17,
                          dynamic_axes={"image": {0: "batch"}, "logits": {0: "batch"}}, dynamo=False)
        quant_pre_process(str(full), str(prepared))
        quantize_static(str(prepared), str(OUT), Calibration(train_set, sticker), quant_format=QuantFormat.QDQ,
                        per_channel=True, activation_type=QuantType.QUInt8, weight_type=QuantType.QInt8)
        print(f"wrote {OUT} ({OUT.stat().st_size / 1e6:.0f} MB)")
        for size in (64, 80, 96):
            a = fooling_rate(full, val_set, sticker, target, size)
            b = fooling_rate(OUT, val_set, sticker, target, size)
            print(f"sticker {size}px  fooled: full precision {a:.1%}, 8-bit {b:.1%}")


if __name__ == "__main__":
    main()
