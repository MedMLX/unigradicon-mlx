<div align="center">

# uniGradICON

Deformable registration of 3D CT and MRI, within one modality or across CT and MRI.

[![PyPI](https://img.shields.io/pypi/v/unigradicon-mlx)](https://pypi.org/project/unigradicon-mlx/)
[![Python](https://img.shields.io/pypi/pyversions/unigradicon-mlx)](https://pypi.org/project/unigradicon-mlx/)
[![Downloads](https://raw.githubusercontent.com/MedMLX/.github/badges/unigradicon-mlx.svg)](https://github.com/MedMLX/.github/blob/badges/README.md)
[![License](https://img.shields.io/badge/License-Apache_2.0-blue)](https://github.com/MedMLX/unigradicon-mlx/blob/v0.2.0/LICENSE)
[![Apple Silicon](https://img.shields.io/badge/Apple_Silicon-MLX-black?logo=apple)](https://github.com/ml-explore/mlx)
[![Hugging Face](https://img.shields.io/badge/%F0%9F%A4%97_Hugging_Face-weights-yellow)](https://huggingface.co/MedMLX/unigradicon-mlx)
[![MedMLX](https://img.shields.io/badge/MedMLX-A51C30)](https://github.com/MedMLX/medmlx)

<a href="https://medmlx.org/models/unigradicon-mlx/"><img src="https://raw.githubusercontent.com/MedMLX/unigradicon-mlx/main/docs/example.png" alt="Coronal abdominal CT of one patient, the CT of a second patient with its liver outlined, and the first CT registered to the second with the same outline" width="100%"></a>

<sub>Contrast-enhanced CT of two patients from <a href="https://doi.org/10.7937/TCIA.5FNA-0924">HCC-TACE-Seg</a> (The Cancer Imaging Archive, CC BY 4.0): case HCC_064 registered to case HCC_063 with uniGradICON. Coronal slices through the liver; the outline is the dataset's liver segmentation of the fixed CT.</sub>

[Model guide](https://medmlx.org/models/unigradicon-mlx/) · [Get started with MedMLX](https://medmlx.org/get-started/) · [Weights](https://huggingface.co/MedMLX/unigradicon-mlx) · [Original model](https://github.com/uncbiag/uniGradICON)

</div>

| Input | Output |
| :--- | :--- |
| Moving and fixed 3D CT or MRI · NIfTI, with an optional moving label map | Registered image, displacement field and registered labels on the fixed grid |

| Model | Weights download | Peak MLX memory | Measured on |
| :--- | ---: | ---: | :--- |
| `unigradicon` | 283 MB | 3.95 GB | 512×512×109 CT to 512×512×99 CT |
| `multigradicon` | 283 MB | 3.95 GB | 512×512×109 CT to 512×512×99 CT |

## Install

Use Python 3.13 or 3.14 on an Apple Silicon Mac with Metal. In a fresh project folder,
create a virtual environment with [uv](https://docs.astral.sh/uv/getting-started/installation/).

```bash
uv venv --python 3.13
source .venv/bin/activate
uv pip install "unigradicon-mlx>=0.2.0"
```

## Run

```python
from unigradicon_mlx import run_unigradicon

result = run_unigradicon(
    moving_path="moving_ct.nii.gz",
    fixed_path="fixed_ct.nii.gz",
    moving_modality="ct",
    fixed_modality="ct",
    moving_segmentation_path="moving_liver.nii.gz",
    output_dir="out",
)
print(result["outputs"]["displacement_field"])
```

For CT to MRI, use multiGradICON. `run_multigradicon` takes the same arguments:

```python
from unigradicon_mlx import run_multigradicon

result = run_multigradicon(
    moving_path="moving_ct.nii.gz",
    fixed_path="fixed_mri.nii.gz",
    moving_modality="ct",
    fixed_modality="mri",
    output_dir="out",
)
```

Weights download from [`MedMLX/unigradicon-mlx`](https://huggingface.co/MedMLX/unigradicon-mlx)
on first use; `medmlx setup unigradicon` and `medmlx setup multigradicon` download ahead of
time. For local weights, pass `weights_path` as a folder containing `unigradicon.safetensors`
or `multigradicon.safetensors`.

To register several pairs with one loaded network, use `load_unigradicon` or
`load_multigradicon`. Each takes `weights_path` and `precision`; each `model.run` call
takes the other arguments of `run_unigradicon`:

```python
from unigradicon_mlx import load_unigradicon

with load_unigradicon() as model:
    for case in ["case1", "case2"]:
        model.run(
            moving_path=f"{case}/moving.nii.gz",
            fixed_path="atlas.nii.gz",
            moving_modality="ct",
            fixed_modality="ct",
            output_dir=f"out/{case}",
        )
```

### Inputs and outputs

| Argument | Meaning |
| --- | --- |
| `moving_path` | 3D NIfTI (`.nii` or `.nii.gz`) to register |
| `fixed_path` | 3D NIfTI that defines the output grid |
| `moving_modality`, `fixed_modality` | Use `"ct"` (−1000 to 1000 HU) or `"mri"` (minimum to 99th percentile) for each scan. uniGradICON requires the same modality for both scans. Use multiGradICON for a CT and MRI pair. |
| `moving_segmentation_path` | Optional integer label map (0 to 65535) on the moving grid, warped with nearest-neighbor interpolation |
| `output_dir` | Directory for `warped_moving.nii.gz`, `displacement_field.nii.gz` and, with a label map, `warped_segmentation.nii.gz`; created if missing |
| `weights_path` | Optional folder containing `unigradicon.safetensors` or `multigradicon.safetensors` |
| `precision` | `source-fp32` (default, float32) or `fast-fp16` (U-Net convolutions in float16; the displacement field and warping stay float32) |
| `overwrite` | `False` by default; existing outputs are replaced only when `True` |

- **Displacement field:** 5D NIfTI `(X, Y, Z, 1, 3)` with intent `vector`, LPS components
  in millimeters, on the fixed grid. Each vector points from a fixed voxel to its moving
  location (moving point = fixed point + vector), so SimpleITK and ANTs read it as a
  `DisplacementFieldTransform` that reproduces `warped_moving.nii.gz`.
- **Out of view:** fixed voxels that map outside the moving image are 0 in both warped
  outputs, as in ITK's `ResampleImageFilter`.
- **Return value:** `{"outputs": {...}, "artifacts": {...}, "details": {...}}`, with one
  output path per file. `details` holds the weights revision, variant, precision,
  modalities, grid shapes and mean and maximum displacement.
- **Errors:** invalid volumes, modalities or label maps raise `InvalidInputError`; missing
  weights raise `AssetNotReadyError`.

### Limits

- **Instance optimization:** upstream refines each pair with 50 iterations by default
  (`--io_iterations 50`). This runtime skips that step, as in `--io_iterations None`.
- **Orientation:** Unlike upstream, this runtime reorients the moving scan and its
  labels to the fixed scan’s axes before registration. The unreleased development
  version also rejects scans without a coded NIfTI sform or qform; 0.2.0 does not
  check this.

## Use with MedMLX

Follow the [MedMLX MCP setup guide](https://github.com/MedMLX/medmlx/blob/main/docs/mcp.md) to run `unigradicon` or `multigradicon` from an MCP client. Weights download on first use.

For the CLI and MCP server, install the `vision` group in an isolated tool
environment. Skip the install if you already have `medmlx[all,mcp]`.

```sh
uv tool install --python 3.13 "medmlx[vision,mcp]>=0.17.0"
medmlx doctor unigradicon
medmlx describe unigradicon
```

Inspect `outputs/cli-registration/warped_moving.nii.gz` and `warped_segmentation.nii.gz` over the fixed CT.

```sh
medmlx run unigradicon moving_path=moving_ct.nii.gz fixed_path=fixed_ct.nii.gz \
  moving_modality=ct fixed_modality=ct moving_segmentation_path=moving_liver.nii.gz \
  output_dir=outputs/cli-registration
```

## License

[Apache-2.0](https://github.com/MedMLX/unigradicon-mlx/blob/v0.2.0/LICENSE). See [third-party notices](https://github.com/MedMLX/unigradicon-mlx/blob/v0.2.0/THIRD_PARTY_NOTICES.md). The uniGradICON and multiGradICON weights by the University of North Carolina at Chapel Hill are Apache-2.0.
