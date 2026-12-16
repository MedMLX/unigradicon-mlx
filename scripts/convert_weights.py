"""Convert uniGradICON and multiGradICON PyTorch checkpoints to SafeTensors for MLX."""

from __future__ import annotations

import json
import sys
import urllib.request
from pathlib import Path

import numpy as np
import torch
from safetensors.numpy import save_file

URLS = {
    "unigradicon": "https://github.com/uncbiag/uniGradICON/releases/download/unigradicon_weights/Step_2_final.trch",
    "multigradicon": "https://github.com/uncbiag/uniGradICON/releases/download/multigradicon_weights/Step_2_final.trch",
}


def convert(output_dir: Path, work_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    work_dir.mkdir(parents=True, exist_ok=True)
    for name, url in URLS.items():
        raw = work_dir / f"{name}.trch"
        if not raw.exists():
            print(f"Downloading {name} from {url}...", flush=True)
            urllib.request.urlretrieve(url, raw)
        sd = torch.load(raw, map_location="cpu", weights_only=True)
        tensors: dict[str, np.ndarray] = {}
        for key, val in sd.items():
            if key.endswith(".num_batches_tracked"):
                continue
            arr = val.detach().cpu().to(torch.float32).numpy()
            if ".upConvs." in key and key.endswith(".weight") and arr.ndim == 5:
                # ConvTranspose3d: (C_in, C_out, KD, KH, KW) -> MLX: (C_out, KD, KH, KW, C_in)
                arr = np.ascontiguousarray(arr.transpose(1, 2, 3, 4, 0))
            elif arr.ndim == 5:
                # PyTorch Conv3d: (C_out, C_in, KD, KH, KW) -> MLX: (C_out, KD, KH, KW, C_in)
                arr = np.ascontiguousarray(arr.transpose(0, 2, 3, 4, 1))
            tensors[key] = np.ascontiguousarray(arr)
        out_path = output_dir / f"{name}.safetensors"
        save_file(tensors, str(out_path))
        size_mb = out_path.stat().st_size / 1e6
        print(f"Saved {len(tensors)} tensors to {out_path} ({size_mb:.1f} MB)")
    (output_dir / "config.json").write_text(
        json.dumps(
            {
                "architectures": ["UniGradICONNet"],
                "model_type": "unigradicon",
                "input_shape": [1, 1, 175, 175, 175],
                "variants": ["unigradicon", "multigradicon"],
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )


if __name__ == "__main__":
    convert(Path(sys.argv[1]), Path(sys.argv[2]))
