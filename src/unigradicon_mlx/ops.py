"""Exact 3D pooling, trilinear resizing, and border-clamped coordinate warping in MLX."""

from __future__ import annotations

from functools import lru_cache
from typing import TYPE_CHECKING

from medmlx_core.runtime import import_mlx

if TYPE_CHECKING:
    from medmlx_core.typing import MetalKernel, MlxRuntime
    from mlx.core import array

mx = import_mlx()


def identity_grid_3d(shape: tuple[int, int, int]) -> array:
    """Return ``(1, D, H, W, 3)`` normalized identity coordinates in ``[0, 1]^3``."""
    d, h, w = shape
    gz = (
        mx.arange(d, dtype=mx.float32) / float(d - 1) if d > 1 else mx.zeros((1,), dtype=mx.float32)
    )
    gy = (
        mx.arange(h, dtype=mx.float32) / float(h - 1) if h > 1 else mx.zeros((1,), dtype=mx.float32)
    )
    gx = (
        mx.arange(w, dtype=mx.float32) / float(w - 1) if w > 1 else mx.zeros((1,), dtype=mx.float32)
    )
    zz, yy, xx = mx.meshgrid(gz, gy, gx, indexing="ij")
    return mx.stack([zz, yy, xx], axis=-1)[None, ...]


def avg_pool3d_ceil2(x: array) -> array:
    """3D average pooling with kernel 2, stride 2, and ``ceil_mode=True`` on ``(N, D, H, W, C)``."""
    n, d, h, w, c = x.shape
    pd = d % 2
    ph = h % 2
    pw = w % 2
    dtype = x.dtype
    ones = mx.ones((1, d, h, w, 1), dtype=dtype)
    if pd or ph or pw:
        x = mx.pad(x, [(0, 0), (0, pd), (0, ph), (0, pw), (0, 0)])
        ones = mx.pad(ones, [(0, 0), (0, pd), (0, ph), (0, pw), (0, 0)])
    d2 = (d + pd) // 2
    h2 = (h + ph) // 2
    w2 = (w + pw) // 2
    summed = mx.sum(mx.reshape(x, (n, d2, 2, h2, 2, w2, 2, c)), axis=(2, 4, 6))
    counts = mx.sum(mx.reshape(ones, (1, d2, 2, h2, 2, w2, 2, 1)), axis=(2, 4, 6))
    return summed / counts


def _resize_1d_linear(x: array, axis: int, out_size: int, *, align_corners: bool) -> array:
    in_size = x.shape[axis]
    if in_size == out_size:
        return x
    if align_corners:
        if out_size == 1:
            coords = mx.zeros((1,), dtype=mx.float32)
        else:
            step = float(in_size - 1) / float(out_size - 1)
            coords = mx.arange(out_size, dtype=mx.float32) * step
    else:
        scale = float(in_size) / float(out_size)
        coords = (mx.arange(out_size, dtype=mx.float32) + 0.5) * scale - 0.5
        coords = mx.clip(coords, 0.0, float(in_size - 1))
    i0 = mx.floor(coords).astype(mx.int32)
    i1 = mx.minimum(i0 + 1, in_size - 1)
    frac = coords - i0.astype(mx.float32)
    shape = [1] * x.ndim
    shape[axis] = out_size
    dtype = x.dtype
    w1 = mx.reshape(frac, tuple(shape)).astype(dtype)
    w0 = mx.array(1.0, dtype=dtype) - w1
    return mx.take(x, i0, axis=axis) * w0 + mx.take(x, i1, axis=axis) * w1


def trilinear_resize_3d(
    x: array, size: tuple[int, int, int], *, align_corners: bool = False
) -> array:
    """Separable 3D trilinear resize on ``(N, D, H, W, C)`` matching ``F.interpolate``."""
    out = _resize_1d_linear(x, 1, size[0], align_corners=align_corners)
    out = _resize_1d_linear(out, 2, size[1], align_corners=align_corners)
    return _resize_1d_linear(out, 3, size[2], align_corners=align_corners)


def trilinear_upsample_2x(x: array) -> array:
    """2x trilinear upsample with ``align_corners=False`` on ``(N, D, H, W, C)``."""
    _, d, h, w, _ = x.shape
    return trilinear_resize_3d(x, (d * 2, h * 2, w * 2), align_corners=False)


_GRID_SAMPLE_THREADS = 256

_GRID_SAMPLE_3D_BORDER_TRILINEAR = r"""
#pragma clang fp contract(off)
const uint N = dims[0];
const uint D = dims[1];
const uint H = dims[2];
const uint W = dims[3];
const uint C = dims[4];
const uint OD = dims[5];
const uint OH = dims[6];
const uint OW = dims[7];
const ulong out_spatial = ulong(OD) * ulong(OH) * ulong(OW);
const ulong total_voxels = ulong(N) * out_spatial;
const ulong vox = ulong(thread_position_in_grid.x);
if (vox >= total_voxels) return;

const uint n = uint(vox / out_spatial);
const ulong coord_base = vox * ulong(3);
const float max_z = float(D > 0 ? D - 1 : 0);
const float max_y = float(H > 0 ? H - 1 : 0);
const float max_x = float(W > 0 ? W - 1 : 0);

const float fz = metal::max(0.0f, metal::min(coords[coord_base + 0] * max_z, max_z));
const float fy = metal::max(0.0f, metal::min(coords[coord_base + 1] * max_y, max_y));
const float fx = metal::max(0.0f, metal::min(coords[coord_base + 2] * max_x, max_x));

const uint z0 = metal::min(uint(metal::floor(fz)), D - 1);
const uint y0 = metal::min(uint(metal::floor(fy)), H - 1);
const uint x0 = metal::min(uint(metal::floor(fx)), W - 1);
const uint z1 = metal::min(z0 + 1, D - 1);
const uint y1 = metal::min(y0 + 1, H - 1);
const uint x1 = metal::min(x0 + 1, W - 1);

const float wz1 = fz - float(z0);
const float wy1 = fy - float(y0);
const float wx1 = fx - float(x0);
const float wz0 = 1.0f - wz1;
const float wy0 = 1.0f - wy1;
const float wx0 = 1.0f - wx1;

const ulong hw = ulong(H) * ulong(W);
const ulong batch_base = ulong(n) * ulong(D) * hw;
const ulong z0_base = batch_base + ulong(z0) * hw;
const ulong z1_base = batch_base + ulong(z1) * hw;
const ulong y0_off = ulong(y0) * ulong(W);
const ulong y1_off = ulong(y1) * ulong(W);

const ulong b000 = (z0_base + y0_off + ulong(x0)) * ulong(C);
const ulong b001 = (z0_base + y0_off + ulong(x1)) * ulong(C);
const ulong b010 = (z0_base + y1_off + ulong(x0)) * ulong(C);
const ulong b011 = (z0_base + y1_off + ulong(x1)) * ulong(C);
const ulong b100 = (z1_base + y0_off + ulong(x0)) * ulong(C);
const ulong b101 = (z1_base + y0_off + ulong(x1)) * ulong(C);
const ulong b110 = (z1_base + y1_off + ulong(x0)) * ulong(C);
const ulong b111 = (z1_base + y1_off + ulong(x1)) * ulong(C);

const ulong out_base = vox * ulong(C);
for (uint ch = 0; ch < C; ++ch) {
  const float c00 = vol[b000 + ch] * wx0 + vol[b001 + ch] * wx1;
  const float c01 = vol[b010 + ch] * wx0 + vol[b011 + ch] * wx1;
  const float c10 = vol[b100 + ch] * wx0 + vol[b101 + ch] * wx1;
  const float c11 = vol[b110 + ch] * wx0 + vol[b111 + ch] * wx1;
  const float c0 = c00 * wy0 + c01 * wy1;
  const float c1 = c10 * wy0 + c11 * wy1;
  out[out_base + ch] = c0 * wz0 + c1 * wz1;
}
"""


@lru_cache(maxsize=4)
def _trilinear_border_kernel(runtime: MlxRuntime) -> MetalKernel:
    return runtime.fast.metal_kernel(
        name="unigradicon_grid_sample_3d_border_trilinear",
        input_names=["vol", "coords", "dims"],
        output_names=["out"],
        source=_GRID_SAMPLE_3D_BORDER_TRILINEAR,
    )


def grid_sample_3d_border(
    volume: array,
    coords_01: array,
    *,
    mode: str = "bilinear",
) -> array:
    """Sample ``volume`` ``(N, D, H, W, C)`` at normalized ``coords_01`` ``(N, Od, Oh, Ow, 3)``.

    Matches ICON's ``compute_warped_image_multiNC`` with ``align_corners=True`` and
    border clamping (``zero_boundary=False``). Coordinates are ordered ``(z, y, x)``
    in ``[0, 1]^3`` matching ``(D, H, W)``. Always computes and returns float32.
    """
    if volume.ndim != 5 or coords_01.ndim != 5:
        raise ValueError(
            f"Expected 5D volume and coords_01; got {volume.shape} and {coords_01.shape}"
        )
    n, d, h, w, c = (int(dim) for dim in volume.shape)
    cn, od, oh, ow, cc = (int(dim) for dim in coords_01.shape)
    if n != cn or cc != 3 or min(n, d, h, w, c, od, oh, ow) <= 0:
        raise ValueError(
            f"Invalid grid_sample_3d_border shapes: volume={volume.shape}, coords={coords_01.shape}"
        )
    if mode not in ("bilinear", "nearest"):
        raise ValueError(f"mode must be 'bilinear' or 'nearest', got {mode!r}")

    vol_f32 = mx.contiguous(
        volume if volume.dtype == mx.float32 else volume.astype(mx.float32)
    )
    coords_f32 = mx.contiguous(
        coords_01 if coords_01.dtype == mx.float32 else coords_01.astype(mx.float32)
    )

    if mode == "nearest":
        fz = mx.clip(coords_f32[..., 0] * float(max(d - 1, 0)), 0.0, float(d - 1))
        fy = mx.clip(coords_f32[..., 1] * float(max(h - 1, 0)), 0.0, float(h - 1))
        fx = mx.clip(coords_f32[..., 2] * float(max(w - 1, 0)), 0.0, float(w - 1))
        iz = mx.clip(mx.floor(fz + 0.5).astype(mx.int32), 0, d - 1)
        iy = mx.clip(mx.floor(fy + 0.5).astype(mx.int32), 0, h - 1)
        ix = mx.clip(mx.floor(fx + 0.5).astype(mx.int32), 0, w - 1)
        hw = h * w
        n_off = mx.arange(n, dtype=mx.int32)[:, None, None, None] * (d * hw)
        flat = mx.reshape(vol_f32, (n * d * hw, c))
        idx = mx.reshape(n_off + iz * hw + iy * w + ix, (-1,))
        return mx.reshape(flat[idx], (n, od, oh, ow, c))

    total_voxels = n * od * oh * ow
    grid_x = -(-total_voxels // _GRID_SAMPLE_THREADS) * _GRID_SAMPLE_THREADS
    dims = mx.array([n, d, h, w, c, od, oh, ow], dtype=mx.uint32)
    kernel = _trilinear_border_kernel(mx)
    return kernel(
        inputs=[vol_f32, coords_f32, dims],
        grid=(grid_x, 1, 1),
        threadgroup=(_GRID_SAMPLE_THREADS, 1, 1),
        output_shapes=[(n, od, oh, ow, c)],
        output_dtypes=[mx.float32],
    )[0]
