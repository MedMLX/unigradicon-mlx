"""Contract and numerical tests for uniGradICON / multiGradICON MLX."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, cast

import nibabel as nib
import numpy as np
import pytest
from medmlx_core.errors import AssetNotReadyError, InvalidInputError
from medmlx_core.runtime import import_mlx
from medmlx_core.transforms import orient
from medmlx_core.volumes import read_volume, save_nifti, write_volume
from mlx import nn
from numpy.typing import NDArray

if TYPE_CHECKING:
    from mlx.core import array

from unigradicon_mlx.medmlx import (
    preprocess_intensity,
    resample_on_fixed_grid,
    run_multigradicon,
    run_unigradicon,
)
from unigradicon_mlx.model import TallUNet2, pad_or_crop_channels, polyphase_conv_transpose3d
from unigradicon_mlx.ops import (
    avg_pool3d_ceil2,
    grid_sample_3d_border,
    identity_grid_3d,
    trilinear_resize_3d,
    trilinear_upsample_2x,
)

mx = import_mlx()


def test_identity_grid_and_grid_sample_border() -> None:
    """Identity sampling reproduces the input and out-of-bounds coordinates clamp to border."""
    vol = mx.array(np.arange(24, dtype=np.float32).reshape(1, 2, 3, 4, 1))
    grid = identity_grid_3d((2, 3, 4))
    sampled = grid_sample_3d_border(vol, grid)
    mx.eval(sampled)
    np.testing.assert_allclose(
        np.asarray(sampled, dtype=np.float32), np.asarray(vol, dtype=np.float32), atol=1e-6
    )

    # Coordinate (-1, -1, -1) clamps to (0, 0, 0); (2, 2, 2) clamps to (1, 2, 3).
    far_grid = mx.array(np.array([[[[[-1.0, -1.0, -1.0], [2.0, 2.0, 2.0]]]]], dtype=np.float32))
    clamped = grid_sample_3d_border(vol, far_grid)
    mx.eval(clamped)
    np.testing.assert_allclose(
        np.asarray(clamped, dtype=np.float32).ravel(), [0.0, 23.0], atol=1e-6
    )


def test_avg_pool3d_ceil2_and_trilinear_ops() -> None:
    """Ceil-mode 2x2x2 average pooling handles odd sizes and matches partial-window averaging."""
    x = mx.ones((1, 5, 5, 5, 2), dtype=mx.float32) * 3.0
    pooled = avg_pool3d_ceil2(x)
    mx.eval(pooled)
    assert pooled.shape == (1, 3, 3, 3, 2)
    np.testing.assert_allclose(np.asarray(pooled, dtype=np.float32), 3.0, atol=1e-6)

    # Single-voxel corner check for exact count_include_pad=False divisor on odd edge.
    ramp = mx.array(np.arange(27, dtype=np.float32).reshape(1, 3, 3, 3, 1))
    p = avg_pool3d_ceil2(ramp)
    mx.eval(p)
    assert p.shape == (1, 2, 2, 2, 1)
    assert float(np.asarray(p, dtype=np.float32)[0, 1, 1, 1, 0]) == pytest.approx(26.0, abs=1e-6)

    up = trilinear_upsample_2x(p)
    mx.eval(up)
    assert up.shape == (1, 4, 4, 4, 1)

    resized = trilinear_resize_3d(x, (4, 6, 8))
    mx.eval(resized)
    assert resized.shape == (1, 4, 6, 8, 2)
    np.testing.assert_allclose(np.asarray(resized, dtype=np.float32), 3.0, atol=1e-6)


def test_pad_or_crop_channels_matches_icon_leading_pad() -> None:
    """Channel padding prepends zeros on the leading side to match ICON's pad_or_crop."""
    x = mx.ones((1, 2, 2, 2, 3), dtype=mx.float32)
    padded = pad_or_crop_channels(x, 5)
    cropped = pad_or_crop_channels(x, 2)
    mx.eval(padded, cropped)
    assert padded.shape == (1, 2, 2, 2, 5)
    np.testing.assert_array_equal(np.asarray(padded, dtype=np.float32)[..., :2], 0.0)
    np.testing.assert_array_equal(np.asarray(padded, dtype=np.float32)[..., 2:], 1.0)
    assert cropped.shape == (1, 2, 2, 2, 2)


def test_preprocess_intensity_ct_and_mri() -> None:
    """CT maps [-1000, 1000] to [0, 1]; MRI maps [min, p99] to [0, 1]; constants are rejected."""
    ct = np.array([[[-2000.0, -1000.0, 0.0, 1000.0, 3000.0]]], dtype=np.float32)
    np.testing.assert_allclose(
        preprocess_intensity(ct, "ct").ravel(),
        [0.0, 0.0, 0.5, 1.0, 1.0],
        atol=1e-6,
    )
    mri = np.linspace(10.0, 110.0, 101, dtype=np.float32).reshape(1, 1, 101)
    norm_mri = preprocess_intensity(mri, "mri")
    assert float(norm_mri.min()) == pytest.approx(0.0, abs=1e-6)
    assert float(norm_mri.max()) == pytest.approx(1.0, abs=1e-6)
    with pytest.raises(InvalidInputError, match="constant"):
        preprocess_intensity(np.ones((2, 2, 2), dtype=np.float32), "mri")
    with pytest.raises(InvalidInputError, match="constant"):
        preprocess_intensity(np.full((2, 2, 2), -3000.0, dtype=np.float32), "ct")


def test_polyphase_conv_transpose_matches_mlx() -> None:
    """The polyphase decoder upsampling equals MLX's own ConvTranspose3d(k=4, s=2, p=1)."""
    mx.random.seed(0)
    layer = nn.ConvTranspose3d(3, 5, kernel_size=4, stride=2, padding=1)
    x = mx.random.normal((1, 5, 6, 7, 3))
    expected = layer(x)
    actual = polyphase_conv_transpose3d(layer, x)
    mx.eval(expected, actual)
    assert actual.shape == expected.shape == (1, 10, 12, 14, 5)
    np.testing.assert_allclose(
        np.asarray(actual, dtype=np.float32), np.asarray(expected, dtype=np.float32), atol=1e-5
    )


def test_tallunet2_small_forward_shape() -> None:
    """TallUNet2 handles odd spatial dimensions through 5 residual down/up stages."""
    net = TallUNet2()
    a = mx.zeros((1, 17, 17, 17, 1), dtype=mx.float32)
    b = mx.zeros((1, 17, 17, 17, 1), dtype=mx.float32)
    out = net(a, b)
    mx.eval(out)
    assert out.shape == (1, 17, 17, 17, 3)


def test_resample_follows_upstream_extent_aligned_map() -> None:
    """Fixed voxels land where upstream's composed ITK transform puts them on the moving grid.

    A uniform one-voxel network shift along z pushes the last fixed slice past the moving
    extent, where ITK's ResampleImageFilter writes 0.
    """
    network = (4, 5, 6)
    moving_shape = (6, 7, 9)
    fixed_shape = (3, 4, 5)
    grid = np.stack(
        np.meshgrid(*(np.arange(n) / (n - 1) for n in network), indexing="ij"), axis=-1
    ).astype(np.float32)
    grid[..., 0] += 1.0 / (network[0] - 1)
    phi = mx.array(grid[None])

    mz, my, mx_ = np.meshgrid(*(np.arange(n) for n in moving_shape), indexing="ij")
    moving = (1.0 + mz + 10.0 * my + 100.0 * mx_).astype(np.float32)
    labels = ((7 * mz + 3 * my + mx_) % 5).astype(np.float32)
    moving_affine = np.diag([2.0, 1.0, 0.5, 1.0])
    moving_affine[:3, 3] = [-4.0, 3.0, 10.0]
    fixed_affine = np.diag([1.5, 1.5, 3.0, 1.0])
    fixed_affine[:3, 3] = [1.0, -2.0, 0.0]

    warped, warped_labels, field, mean_mm, max_mm = resample_on_fixed_grid(
        phi, moving, labels, fixed_shape, moving_affine, fixed_affine
    )

    shift = (1.0, 0.0, 0.0)
    index = np.meshgrid(*(np.arange(n, dtype=np.float64) for n in fixed_shape), indexing="ij")
    moving_index = [
        (moving_shape[a] / network[a])
        * ((network[a] / fixed_shape[a]) * (index[a] + 0.5) - 0.5 + shift[a] + 0.5)
        - 0.5
        for a in range(3)
    ]
    inside = np.logical_and.reduce(
        [(m >= -0.5) & (m < n - 0.5) for m, n in zip(moving_index, moving_shape, strict=True)]
    )
    clamped = [np.clip(m, 0, n - 1) for m, n in zip(moving_index, moving_shape, strict=True)]
    expected = np.where(inside, 1.0 + clamped[0] + 10.0 * clamped[1] + 100.0 * clamped[2], 0.0)
    nearest = [np.floor(c + 0.5).astype(int) for c in clamped]
    expected_labels = np.where(inside, labels[nearest[0], nearest[1], nearest[2]], 0.0)
    moving_xyz = np.stack(moving_index[::-1], axis=-1)
    fixed_xyz = np.stack(index[::-1], axis=-1)
    moving_ras = moving_xyz @ moving_affine[:3, :3].T + moving_affine[:3, 3]
    fixed_ras = fixed_xyz @ fixed_affine[:3, :3].T + fixed_affine[:3, 3]
    expected_field = (moving_ras - fixed_ras) * np.array([-1.0, -1.0, 1.0])
    norms = np.linalg.norm(expected_field, axis=-1)

    assert not inside[-1].any() and inside[0].all()
    np.testing.assert_allclose(warped, expected, atol=1e-3)
    assert warped_labels is not None
    np.testing.assert_array_equal(warped_labels, expected_labels)
    np.testing.assert_allclose(field, expected_field, atol=1e-4)
    assert mean_mm == pytest.approx(float(norms.mean()), abs=1e-4)
    assert max_mm == pytest.approx(float(norms.max()), abs=1e-4)


@pytest.mark.parametrize("shift,label", [(0.0078125, 1.0), (0.0, 1.0 + 2**-25), (0.0, -1e-50)])
def test_invalid_moving_labels_fail_before_registration(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, shift: float, label: float
) -> None:
    """Validate the source grid and labels before rounding them to network precision."""
    from unigradicon_mlx import model

    def load(_path: Path, *, precision: str) -> model.UniGradICONNet:
        return model.UniGradICONNet()

    def unexpected_prediction(*args: object) -> None:
        pytest.fail("Invalid segmentation reached prediction")

    monkeypatch.setattr(model, "load_weights", load)
    monkeypatch.setattr(model.UniGradICONNet, "predict_phi", unexpected_prediction)
    (tmp_path / "unigradicon.safetensors").touch()
    image = tmp_path / "image.nii"
    mask = tmp_path / "labels.nii"
    affine = np.eye(4, dtype=np.float64)
    affine[0, 3] = 1024.0
    data = np.arange(24, dtype=np.float32).reshape(2, 3, 4)
    write_volume(image, data, affine, dtype=np.float32)
    labels = np.zeros(data.shape, dtype=np.float64)
    labels[0, 1, 2] = label
    affine[0, 3] += shift
    write_volume(mask, labels, affine, dtype=np.float64)
    with pytest.raises(InvalidInputError, match="moving_segmentation_path"):
        run_unigradicon(
            moving_path=image, fixed_path=image, moving_modality="ct", fixed_modality="ct",
            moving_segmentation_path=mask, weights_path=tmp_path, output_dir=tmp_path / "out",
        )


def test_missing_weights_raise_asset_not_ready(tmp_path: Path) -> None:
    """Both variants reject a weights folder without their SafeTensors file."""
    mov = tmp_path / "moving.nii.gz"
    fix = tmp_path / "fixed.nii.gz"
    arr = np.linspace(-500, 500, 64, dtype=np.float32).reshape(4, 4, 4)
    write_volume(mov, arr, np.eye(4, dtype=np.float64), dtype=np.float32)
    write_volume(fix, arr, np.eye(4, dtype=np.float64), dtype=np.float32)

    with pytest.raises(AssetNotReadyError):
        run_unigradicon(
            moving_path=mov,
            fixed_path=fix,
            output_dir=tmp_path / "out",
            moving_modality="ct",
            fixed_modality="ct",
            weights_path=tmp_path,
        )
    with pytest.raises(AssetNotReadyError):
        run_multigradicon(
            moving_path=mov,
            fixed_path=fix,
            output_dir=tmp_path / "out2",
            moving_modality="ct",
            fixed_modality="mri",
            weights_path=tmp_path,
        )


def test_unimodal_unigradicon_rejects_mismatched_modalities(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Unimodal unigradicon refuses cross-modality pairs before weights load or model run."""
    from unigradicon_mlx import model as icon_model
    from unigradicon_mlx.medmlx import load_unigradicon

    mov = tmp_path / "moving.nii.gz"
    fix = tmp_path / "fixed.nii.gz"
    arr = np.linspace(-500, 500, 64, dtype=np.float32).reshape(4, 4, 4)
    write_volume(mov, arr, np.eye(4, dtype=np.float64), dtype=np.float32)
    write_volume(fix, arr, np.eye(4, dtype=np.float64), dtype=np.float32)

    with pytest.raises(InvalidInputError, match="unimodal"):
        run_unigradicon(
            moving_path=mov,
            fixed_path=fix,
            output_dir=tmp_path / "out_mismatch",
            moving_modality="ct",
            fixed_modality="mri",
            weights_path=tmp_path / "missing_weights_dir",
        )

    def load(_path: Path, *, precision: str) -> icon_model.UniGradICONNet:
        return icon_model.UniGradICONNet()

    monkeypatch.setattr(icon_model, "load_weights", load)
    (tmp_path / "unigradicon.safetensors").touch()
    with load_unigradicon(weights_path=tmp_path) as loaded, pytest.raises(
        InvalidInputError, match="unimodal",
    ):
        loaded.run(
            moving_path=mov,
            fixed_path=fix,
            output_dir=tmp_path / "out_loaded_mismatch",
            moving_modality="mri",
            fixed_modality="ct",
        )


def test_run_validates_inputs_before_weight_lookup(
    tmp_path: Path,
) -> None:
    """One-shot registration rejects invalid inputs and outputs before it looks for weights."""
    from unigradicon_mlx.precision import Precision

    absent_weights = tmp_path / "no_weights"

    mov = tmp_path / "moving.nii.gz"
    fix = tmp_path / "fixed.nii.gz"
    arr = np.linspace(-500, 500, 64, dtype=np.float32).reshape(4, 4, 4)
    write_volume(mov, arr, np.eye(4, dtype=np.float64), dtype=np.float32)
    write_volume(fix, arr, np.eye(4, dtype=np.float64), dtype=np.float32)

    with pytest.raises(InvalidInputError, match="moving_path"):
        run_unigradicon(
            moving_path=tmp_path / "missing.nii.gz",
            fixed_path=fix,
            output_dir=tmp_path / "out_missing",
            moving_modality="ct",
            fixed_modality="ct",
            weights_path=absent_weights,
        )
    with pytest.raises(InvalidInputError, match="precision"):
        run_unigradicon(
            moving_path=mov,
            fixed_path=fix,
            output_dir=tmp_path / "out_precision",
            moving_modality="ct",
            fixed_modality="ct",
            weights_path=absent_weights,
            precision=cast(Precision, "bf16"),
        )
    existing_out = tmp_path / "existing_out"
    existing_out.mkdir()
    (existing_out / "warped_moving.nii.gz").touch()
    with pytest.raises(InvalidInputError, match="overwrite"):
        run_unigradicon(
            moving_path=mov,
            fixed_path=fix,
            output_dir=existing_out,
            moving_modality="ct",
            fixed_modality="ct",
            weights_path=absent_weights,
        )


@pytest.mark.parametrize("uncoded", ["moving", "fixed"])
def test_registration_requires_coded_orientation(tmp_path: Path, uncoded: str) -> None:
    data = np.arange(120, dtype=np.float32).reshape(4, 5, 6)
    for role in ("moving", "fixed"):
        affine = None if role == uncoded else np.eye(4)
        save_nifti(nib.Nifti1Image(data, affine), tmp_path / f"{role}.nii")

    with pytest.raises(InvalidInputError, match=f"{uncoded}_path"):
        run_unigradicon(
            moving_path=tmp_path / "moving.nii",
            fixed_path=tmp_path / "fixed.nii",
            moving_modality="ct",
            fixed_modality="ct",
            weights_path=tmp_path / "missing",
            output_dir=tmp_path / "out",
        )


def test_unigradicon_orients_mismatched_ras_lps_before_registration(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Mismatched LPS/RAS moving volumes are oriented to fixed axes before prediction and warp."""
    from unigradicon_mlx import model as icon_model

    # Asymmetric LPS phantom (4, 5, 6) converted physically to RAS for the fixed volume.
    moving_lps = np.arange(120, dtype=np.float32).reshape(4, 5, 6)
    lps_affine = np.array(
        [
            [-1.5, 0.0, 0.0, 10.0],
            [0.0, -2.0, 0.0, 20.0],
            [0.0, 0.0, 3.0, -5.0],
            [0.0, 0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )
    oriented_fixed, ras_affine = orient(moving_lps[None], lps_affine, "RAS")
    fixed_ras = oriented_fixed[0]
    seg_lps = np.zeros_like(moving_lps)
    seg_lps[0, 1, 2] = 7.0
    oriented_seg, _ = orient(seg_lps[None], lps_affine, "RAS")
    seg_ras = oriented_seg[0]

    mov_path = tmp_path / "moving_lps.nii.gz"
    fix_path = tmp_path / "fixed_ras.nii.gz"
    seg_path = tmp_path / "seg_lps.nii.gz"
    write_volume(mov_path, moving_lps, lps_affine, dtype=np.float32)
    write_volume(fix_path, fixed_ras, ras_affine, dtype=np.float32)
    write_volume(seg_path, seg_lps, lps_affine, dtype=np.uint8)

    class IdentityNet(icon_model.UniGradICONNet):
        def predict_phi(self, moving_175: array, fixed_175: array) -> array:
            # Canonicalized moving array must match fixed array before the CNN runs.
            np.testing.assert_allclose(
                np.asarray(moving_175, dtype=np.float32),
                np.asarray(fixed_175, dtype=np.float32),
                atol=1e-6,
            )
            return identity_grid_3d((4, 5, 6))

    def load(_path: Path, *, precision: str) -> icon_model.UniGradICONNet:
        del precision
        return IdentityNet()

    monkeypatch.setattr(icon_model, "load_weights", load)
    (tmp_path / "unigradicon.safetensors").touch()
    out_dir = tmp_path / "out_oriented"
    result = run_unigradicon(
        moving_path=mov_path,
        fixed_path=fix_path,
        moving_segmentation_path=seg_path,
        moving_modality="ct",
        fixed_modality="ct",
        weights_path=tmp_path,
        output_dir=out_dir,
    )
    warped = read_volume(out_dir / "warped_moving.nii.gz", dtype=np.float32)
    warped_seg = read_volume(out_dir / "warped_segmentation.nii.gz", dtype=None)
    np.testing.assert_allclose(warped.data, fixed_ras, atol=1e-4)
    np.testing.assert_allclose(warped.affine, ras_affine, atol=1e-5)
    np.testing.assert_array_equal(warped_seg.data, seg_ras.astype(np.uint8))
    details = result["details"]
    assert details["mean_displacement_mm"] == 0.0
    assert details["max_displacement_mm"] == 0.0


@pytest.mark.parametrize(("moving", "fixed"), [
    ((43.0, 133.0), (47.0, 137.0)),
    ((47.0, 137.0), (43.0, 133.0)),
    ((35.0, 95.0), (0.0, 53.1)),  # Sheared. Keeping the axis order needs the smaller turn.
])
def test_scans_keep_their_closest_axes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
    moving: tuple[float, float], fixed: tuple[float, float],
) -> None:
    """World axis codes, or the axes of a sheared grid, can pair the wrong voxel axes."""
    from unigradicon_mlx import model as icon_model

    class IdentityNet(icon_model.UniGradICONNet):
        def predict_phi(self, moving_175: array, fixed_175: array) -> array:
            return identity_grid_3d((4, 5, 6))

    def load(_path: Path, *, precision: str) -> icon_model.UniGradICONNet:
        del precision
        return IdentityNet()

    monkeypatch.setattr(icon_model, "load_weights", load)
    (tmp_path / "unigradicon.safetensors").touch()
    data = np.arange(210, dtype=np.float32).reshape(5, 6, 7)
    center = (np.array(data.shape) - 1) / 2
    affines: list[NDArray[np.float64]] = []
    for role, degrees in (("moving", moving), ("fixed", fixed)):
        affine = np.eye(4, dtype=np.float64)
        affine[0, :2], affine[1, :2] = np.cos(np.deg2rad(degrees)), np.sin(np.deg2rad(degrees))
        # Anisotropic voxels must not change which axes are closest.
        affine[:3, :3] @= np.diag([1.0, 3.0, 2.0])
        affine[:3, 3] = -affine[:3, :3] @ center
        write_volume(tmp_path / f"{role}.nii", data, affine, dtype=np.float32)
        affines.append(affine)
    result = run_unigradicon(
        moving_path=tmp_path / "moving.nii",
        fixed_path=tmp_path / "fixed.nii",
        moving_segmentation_path=tmp_path / "moving.nii",
        moving_modality="ct",
        fixed_modality="ct",
        weights_path=tmp_path,
        output_dir=tmp_path / "out",
    )
    for role in ("warped_moving", "warped_segmentation"):
        warped = read_volume(result["outputs"][role], dtype=np.float32)
        np.testing.assert_allclose(warped.data, data, atol=1e-3)
    voxels = np.indices(data.shape).reshape(3, -1)
    shift = (affines[0] - affines[1]) @ np.vstack([voxels, np.ones(voxels.shape[1])])
    farthest = float(np.linalg.norm(shift[:3], axis=0).max())
    assert result["details"]["max_displacement_mm"] == pytest.approx(farthest, abs=2e-3)
