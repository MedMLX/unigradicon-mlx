"""Parity, precision-tier, and memory tests for uniGradICON / multiGradICON optimizations."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

import mlx.nn as nn
import numpy as np
import pytest
from medmlx_core.errors import InvalidInputError
from medmlx_core.runtime import import_mlx
from mlx.utils import tree_flatten

if TYPE_CHECKING:
    from mlx.core import array

from unigradicon_mlx.medmlx import resample_on_fixed_grid
from unigradicon_mlx.model import (
    DownsampleRegistration,
    FunctionFromVectorField,
    TallUNet2,
    TwoStepRegistration,
    UniGradICONNet,
    load_weights,
)
from unigradicon_mlx.ops import grid_sample_3d_border, identity_grid_3d
from unigradicon_mlx.precision import apply_cache_limit, parse_precision, resolve_run_cache_limit

mx = import_mlx()


def _reference_grid_sample_3d_border(
    volume: np.ndarray[tuple[int, ...], np.dtype[np.float32]],
    coords_01: np.ndarray[tuple[int, ...], np.dtype[np.float32]],
) -> np.ndarray[tuple[int, ...], np.dtype[np.float32]]:
    """Independent NumPy float32 8-gather reference for align_corners=True border-clamped warp."""
    n, d, h, w, c = volume.shape
    _, od, oh, ow, _ = coords_01.shape
    v = volume.astype(np.float32)
    co = coords_01.astype(np.float32)
    fz = np.clip(co[..., 0] * np.float32(max(d - 1, 0)), np.float32(0.0), np.float32(d - 1))
    fy = np.clip(co[..., 1] * np.float32(max(h - 1, 0)), np.float32(0.0), np.float32(h - 1))
    fx = np.clip(co[..., 2] * np.float32(max(w - 1, 0)), np.float32(0.0), np.float32(w - 1))
    z0 = np.floor(fz).astype(np.int64)
    y0 = np.floor(fy).astype(np.int64)
    x0 = np.floor(fx).astype(np.int64)
    z1 = np.minimum(z0 + 1, d - 1)
    y1 = np.minimum(y0 + 1, h - 1)
    x1 = np.minimum(x0 + 1, w - 1)
    wz1 = (fz - z0.astype(np.float32))[..., None]
    wy1 = (fy - y0.astype(np.float32))[..., None]
    wx1 = (fx - x0.astype(np.float32))[..., None]
    wz0 = np.float32(1.0) - wz1
    wy0 = np.float32(1.0) - wy1
    wx0 = np.float32(1.0) - wx1
    out = np.empty((n, od, oh, ow, c), dtype=np.float32)
    for b in range(n):
        vb = v[b]
        c00 = vb[z0[b], y0[b], x0[b]] * wx0[b] + vb[z0[b], y0[b], x1[b]] * wx1[b]
        c01 = vb[z0[b], y1[b], x0[b]] * wx0[b] + vb[z0[b], y1[b], x1[b]] * wx1[b]
        c10 = vb[z1[b], y0[b], x0[b]] * wx0[b] + vb[z1[b], y0[b], x1[b]] * wx1[b]
        c11 = vb[z1[b], y1[b], x0[b]] * wx0[b] + vb[z1[b], y1[b], x1[b]] * wx1[b]
        out[b] = (c00 * wy0[b] + c01 * wy1[b]) * wz0[b] + (c10 * wy0[b] + c11 * wy1[b]) * wz1[b]
    return out


@pytest.mark.parametrize(
    ("vol_shape", "out_shape"),
    [
        ((1, 7, 9, 11, 1), (1, 6, 8, 10, 3)),
        ((1, 8, 10, 12, 3), (1, 9, 7, 11, 3)),
        ((2, 5, 6, 7, 3), (2, 4, 5, 6, 3)),
        ((1, 1, 5, 6, 2), (1, 3, 4, 5, 3)),
    ],
)
def test_grid_sample_3d_border_metal_matches_reference(
    vol_shape: tuple[int, int, int, int, int],
    out_shape: tuple[int, int, int, int, int],
) -> None:
    """Fused Metal trilinear kernel matches the reference to <1e-6 including border clamping."""
    rng = np.random.default_rng(42)
    vol_np = rng.standard_normal(vol_shape).astype(np.float32)
    # Include coordinates outside [0, 1] to exercise border clamping alongside interior samples.
    coords_np = rng.uniform(-0.25, 1.25, size=out_shape).astype(np.float32)

    expected = _reference_grid_sample_3d_border(vol_np, coords_np)
    actual = grid_sample_3d_border(mx.array(vol_np), mx.array(coords_np), mode="bilinear")
    mx.eval(actual)
    assert actual.dtype == mx.float32
    max_diff = float(np.max(np.abs(np.asarray(actual, dtype=np.float32) - expected)))
    assert max_diff < 1e-6

    # FP16 inputs still warp and return FP32.
    actual_from_fp16 = grid_sample_3d_border(
        mx.array(vol_np).astype(mx.float16), mx.array(coords_np).astype(mx.float16), mode="bilinear"
    )
    mx.eval(actual_from_fp16)
    assert actual_from_fp16.dtype == mx.float32


def _randomize_batch_norms(net: TallUNet2, seed: int) -> None:
    rng = np.random.default_rng(seed)
    for bn in net.batchNorms:
        c = int(bn.weight.shape[0])
        bn.weight = mx.array(rng.uniform(0.5, 2.0, size=(c,)).astype(np.float32))
        bn.bias = mx.array(rng.uniform(-0.5, 0.5, size=(c,)).astype(np.float32))
        bn.running_mean = mx.array(rng.uniform(-1.0, 1.0, size=(c,)).astype(np.float32))
        bn.running_var = mx.array(rng.uniform(0.25, 3.0, size=(c,)).astype(np.float32))


def _copy_module_weights(src: nn.Module, dst: nn.Module) -> None:
    items = [(k, v.astype(mx.float32)) for k, v in tree_flatten(src.parameters())]
    dst.load_weights(items, strict=True)


def test_tallunet2_folded_bn_matches_unfolded() -> None:
    """Folding BatchNorm into upConvs + residual scales reproduces unfurled TallUNet2."""
    mx.random.seed(11)
    unfolded = TallUNet2(precision="source-fp32")
    unfolded.eval()
    _randomize_batch_norms(unfolded, seed=12)

    folded = TallUNet2(precision="source-fp32")
    folded.eval()
    _copy_module_weights(unfolded, folded)
    before_keys = sorted(k for k, _ in tree_flatten(folded.parameters()))
    assert not folded.batch_norms_folded
    folded.fold_batch_norms()
    assert folded.batch_norms_folded
    # Idempotent second call and parameter tree stays intact.
    folded.fold_batch_norms()
    after_keys = sorted(k for k, _ in tree_flatten(folded.parameters()))
    assert before_keys == after_keys

    rng = np.random.default_rng(13)
    a = mx.array(rng.standard_normal((1, 17, 19, 21, 1)).astype(np.float32))
    b = mx.array(rng.standard_normal((1, 17, 19, 21, 1)).astype(np.float32))
    mx.eval(unfolded.parameters(), folded.parameters(), a, b)

    y_ref = unfolded(a, b)
    y_folded = folded(a, b)
    mx.eval(y_ref, y_folded)
    max_diff = float(
        np.max(np.abs(np.asarray(y_folded, dtype=np.float32) - np.asarray(y_ref, dtype=np.float32)))
    )
    assert max_diff < 1e-5


def test_tallunet2_nax_matches_stock_conv3d(monkeypatch: pytest.MonkeyPatch) -> None:
    """TallUNet2 with NAX enabled matches stock mx.conv3d (MEDMLX_NAX_CONV=0)."""
    mx.random.seed(17)
    net = TallUNet2(precision="source-fp32")
    net.eval()
    _randomize_batch_norms(net, seed=18)
    net.fold_batch_norms()

    rng = np.random.default_rng(19)
    a = mx.array(rng.standard_normal((1, 17, 17, 17, 1)).astype(np.float32))
    b = mx.array(rng.standard_normal((1, 17, 17, 17, 1)).astype(np.float32))
    mx.eval(net.parameters(), a, b)

    monkeypatch.setenv("MEDMLX_NAX_CONV", "0")
    y_stock = net(a, b)
    mx.eval(y_stock)

    monkeypatch.setenv("MEDMLX_NAX_CONV", "1")
    y_nax = net(a, b)
    mx.eval(y_nax)

    max_diff = float(
        np.max(np.abs(np.asarray(y_nax, dtype=np.float32) - np.asarray(y_stock, dtype=np.float32)))
    )
    assert max_diff < 1e-4


def test_fast_fp16_keeps_displacement_and_warp_in_fp32() -> None:
    """fast-fp16 runs internal TallUNet2 in FP16 while keeping displacement & warps in FP32."""
    mx.random.seed(23)
    coarse = FunctionFromVectorField(precision="fast-fp16")
    fine = FunctionFromVectorField(precision="fast-fp16")
    reg = TwoStepRegistration(DownsampleRegistration(coarse), fine, (17, 17, 17))
    reg.eval()
    _randomize_batch_norms(coarse.net, seed=24)
    _randomize_batch_norms(fine.net, seed=25)
    reg.fold_batch_norms()

    assert fine.net.downConvs[0].weight.dtype == mx.float16
    assert fine.net.upConvs[0].weight.dtype == mx.float16
    assert fine.net.lastConv.weight.dtype == mx.float32

    rng = np.random.default_rng(26)
    a = mx.array(rng.uniform(0.0, 1.0, size=(1, 17, 17, 17, 1)).astype(np.float32))
    b = mx.array(rng.uniform(0.0, 1.0, size=(1, 17, 17, 17, 1)).astype(np.float32))
    mx.eval(reg.parameters(), a, b)

    transform = reg.predict(a, b)
    phi = transform(identity_grid_3d((17, 17, 17)), True)
    mx.eval(phi)
    assert phi.shape == (1, 17, 17, 17, 3)
    assert phi.dtype == mx.float32
    assert np.all(np.isfinite(np.asarray(phi, dtype=np.float32)))


def test_load_weights_folds_batch_norms_and_validates_precision(tmp_path: Path) -> None:
    """load_weights loads strict SafeTensors weights, folds all 4 TallUNet2 BNs, and sets tier."""
    mx.random.seed(31)
    src = UniGradICONNet(precision="source-fp32")
    src.eval()
    tensors: dict[str, array] = {}
    for key, arr in tree_flatten(src.parameters()):
        tensors[key] = arr.astype(mx.float32)
    # Include upstream PyTorch num_batches_tracked metadata to verify it is ignored cleanly.
    tensors["regis_net.netPsi.net.batchNorms.0.num_batches_tracked"] = mx.array(42, dtype=mx.int32)
    ckpt = tmp_path / "unigradicon.safetensors"
    mx.save_safetensors(str(ckpt), tensors)

    loaded_fp32 = load_weights(ckpt, precision="source-fp32")
    assert loaded_fp32.precision == "source-fp32"
    assert loaded_fp32.regis_net.netPsi.net.batch_norms_folded
    assert loaded_fp32.regis_net.netPsi.net.downConvs[0].weight.dtype == mx.float32

    loaded_fp16 = load_weights(ckpt, precision="fast-fp16")
    assert loaded_fp16.precision == "fast-fp16"
    assert loaded_fp16.regis_net.netPsi.net.batch_norms_folded
    assert loaded_fp16.regis_net.netPsi.net.downConvs[0].weight.dtype == mx.float16
    assert loaded_fp16.regis_net.netPsi.net.lastConv.weight.dtype == mx.float32

    with pytest.raises(InvalidInputError, match="precision"):
        parse_precision("bf16")


def test_resample_slabbed_multislab_parity_and_bounded_memory() -> None:
    """Multi-slab resample_on_fixed_grid matches dense float64 coordinates with bounded peak."""
    network = (16, 16, 16)
    moving_shape = (24, 28, 32)
    fixed_shape = (25, 29, 31)  # Spans 4 slabs (_SLAB = 8).
    grid = np.stack(
        np.meshgrid(*(np.arange(n) / (n - 1) for n in network), indexing="ij"), axis=-1
    ).astype(np.float32)
    # Smooth displacement along all 3 axes.
    grid[..., 0] += 0.5 / (network[0] - 1)
    grid[..., 1] -= 0.25 / (network[1] - 1)
    grid[..., 2] += 0.75 / (network[2] - 1)
    phi = mx.array(grid[None])

    rng = np.random.default_rng(77)
    moving = rng.uniform(0.0, 100.0, size=moving_shape).astype(np.float32)
    moving_affine = np.diag([1.2, 1.0, 2.0, 1.0])
    fixed_affine = np.diag([1.0, 1.5, 1.5, 1.0])

    mx.clear_cache()
    mx.reset_peak_memory()
    warped, seg, field, mean_mm, max_mm = resample_on_fixed_grid(
        phi, moving, None, fixed_shape, moving_affine, fixed_affine
    )
    peak_gb = mx.get_peak_memory() / 1e9
    assert seg is None
    assert warped.shape == fixed_shape
    assert field.shape == (*fixed_shape, 3)
    assert peak_gb < 0.25

    shift = (0.5, -0.25, 0.75)
    index = np.meshgrid(*(np.arange(n, dtype=np.float64) for n in fixed_shape), indexing="ij")
    moving_index = [
        (moving_shape[a] / network[a])
        * ((network[a] / fixed_shape[a]) * (index[a] + 0.5) - 0.5 + shift[a] + 0.5)
        - 0.5
        for a in range(3)
    ]
    moving_xyz = np.stack(moving_index[::-1], axis=-1)
    fixed_xyz = np.stack(index[::-1], axis=-1)
    expected_field = (
        (moving_xyz @ moving_affine[:3, :3].T + moving_affine[:3, 3])
        - (fixed_xyz @ fixed_affine[:3, :3].T + fixed_affine[:3, 3])
    ) * np.array([-1.0, -1.0, 1.0])
    norms = np.linalg.norm(expected_field, axis=-1)
    np.testing.assert_allclose(field, expected_field, atol=1e-3)
    assert mean_mm == pytest.approx(float(norms.mean()), abs=1e-3)
    assert max_mm == pytest.approx(float(norms.max()), abs=1e-3)


def test_cache_limit_env_parsing(monkeypatch: pytest.MonkeyPatch) -> None:
    """MEDMLX_MLX_CACHE_LIMIT_MB accepts integer MiB or 'unlimited' and rejects bad values."""
    monkeypatch.setenv("MEDMLX_MLX_CACHE_LIMIT_MB", "256")
    assert resolve_run_cache_limit(512 * 1024**2) == 256 * 1024**2
    assert apply_cache_limit(mx) == 256 * 1024**2

    monkeypatch.setenv("MEDMLX_MLX_CACHE_LIMIT_MB", "unlimited")
    assert resolve_run_cache_limit(512 * 1024**2) is None
    assert apply_cache_limit(mx) is None

    monkeypatch.setenv("MEDMLX_MLX_CACHE_LIMIT_MB", "²")
    with pytest.raises(InvalidInputError, match="MEDMLX_MLX_CACHE_LIMIT_MB"):
        resolve_run_cache_limit(512 * 1024**2)
