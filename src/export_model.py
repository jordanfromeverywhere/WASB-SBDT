#!/usr/bin/env python3
"""Export a trained WASB (HRNet) bowling ball detector to on-device formats.

Run from inside the WASB repo so it can build the model:
    cp pipeline/export_model.py WASB-SBDT/src/
    cd WASB-SBDT/src
    python export_model.py --ckpt <outputs>/best_model.pth.tar --out ../../export

Produces:
    bowlball_wasb.onnx        (verified-shape reference)
    bowlball_wasb.mlpackage   (iOS CoreML, fp16, ANE)   [needs coremltools]
    bowlball_wasb_int8.tflite (Android)                 [needs onnx2tf]

Model I/O (from configs/model/wasb.yaml):
  INPUT  (1, 9, 288, 512)  = 3 consecutive RGB frames stacked on the channel axis,
                             each /255 then ImageNet-normalized
                             (mean [0.485,0.456,0.406], std [0.229,0.224,0.225]).
  OUTPUT (1, 3, 288, 512)  = heatmap logits, one per input frame. The SIGMOID is
                             folded into the export so the device only needs a
                             weighted-centroid over the CURRENT frame's channel (2).
"""
import argparse
from pathlib import Path
import torch
import torch.nn as nn
from omegaconf import OmegaConf
from models import build_model

H, W, FRAMES = 288, 512, 3   # defaults; override with --height/--width to match training res


class ExportWrapper(nn.Module):
    """WASB HRNet + sigmoid folded in. Returns the current frame's heatmap (0..1)."""
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, x):                       # x: (1, 9, 288, 512)
        out = self.model(x)
        # WASB HRNet returns {scale: tensor}; scale 0 is the full-res heatmap
        hm = out[0] if isinstance(out, (list, tuple, dict)) else out   # (1, 3, H, W)
        return torch.sigmoid(hm)                # device does centroid, not sigmoid


def load_model(ckpt):
    cfg = OmegaConf.load("configs/model/wasb.yaml")
    model = build_model(OmegaConf.create({"model": cfg}))   # HRNet needs DictConfig (cfg.MODEL.EXTRA)
    state = torch.load(ckpt, map_location="cpu")
    model.load_state_dict(state["model_state_dict"])
    model.eval()
    return ExportWrapper(model).eval()


def main():
    global H, W, FRAMES
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--out", default="export")
    ap.add_argument("--height", type=int, default=H, help="model input height (match training res)")
    ap.add_argument("--width", type=int, default=W, help="model input width (match training res)")
    ap.add_argument("--frames", type=int, default=FRAMES)
    args = ap.parse_args()
    H, W, FRAMES = args.height, args.width, args.frames
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)

    model = load_model(args.ckpt)
    dummy = torch.randn(1, FRAMES * 3, H, W)
    with torch.no_grad():
        y = model(dummy)
    assert tuple(y.shape) == (1, FRAMES, H, W), f"unexpected output {tuple(y.shape)}"
    print(f"forward OK, output {tuple(y.shape)} in [{y.min():.3f},{y.max():.3f}]")

    onnx_path = out / "bowlball_wasb.onnx"
    torch.onnx.export(model, dummy, str(onnx_path), input_names=["frames"],
                      output_names=["heatmap"], opset_version=13,
                      dynamic_axes=None)
    print(f"wrote {onnx_path}")

    # ---- CoreML (iOS) ----
    try:
        import coremltools as ct
        traced = torch.jit.trace(model, dummy)
        mlmodel = ct.convert(
            traced,
            inputs=[ct.TensorType(name="frames", shape=(1, FRAMES * 3, H, W))],
            compute_precision=ct.precision.FLOAT16,
            compute_units=ct.ComputeUnit.CPU_AND_NE,
            minimum_deployment_target=ct.target.iOS16,
        )
        mlmodel.save(str(out / "bowlball_wasb.mlpackage"))
        print(f"wrote {out/'bowlball_wasb.mlpackage'}")
    except Exception as e:
        print(f"[coreml] skipped ({type(e).__name__}: {e}). pip install coremltools")

    # ---- TFLite (Android) ----
    try:
        import onnx2tf  # noqa: F401
        import subprocess
        subprocess.run(["onnx2tf", "-i", str(onnx_path), "-o", str(out / "tflite"),
                        "-oiqt"], check=True)   # -oiqt = int8 quantized
        print(f"wrote {out/'tflite'} (int8 .tflite inside)")
    except Exception as e:
        print(f"[tflite] skipped ({type(e).__name__}: {e}). pip install onnx2tf")

    print("\nDrop bowlball_wasb.mlpackage into app-expo/modules/bowltrax-cv/ios/ and "
          "rebuild. The Swift processor feeds a 3-frame 9-channel input (see the "
          "updated BowlTraxFrameProcessor.swift).")


if __name__ == "__main__":
    main()
