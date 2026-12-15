"""Pure MLX implementation of uniGradICON and multiGradICON 3D deformable registration."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import TYPE_CHECKING

import mlx.nn as nn
from medmlx_core.errors import AssetNotReadyError
from medmlx_core.nax_conv import (
    PackActivation,
    PackedWeightCache,
    nax_available,
    nax_conv3d,
    nax_conv3d_beneficial,
    nax_eligible,
)
from medmlx_core.runtime import import_mlx

from unigradicon_mlx.ops import (
    avg_pool3d_ceil2,
    grid_sample_3d_border,
    identity_grid_3d,
    trilinear_upsample_2x,
)
from unigradicon_mlx.precision import Precision, apply_cache_limit, parse_precision

if TYPE_CHECKING:
    from mlx.core import array

mx = import_mlx()

NETWORK_SHAPE: tuple[int, int, int] = (175, 175, 175)
DOWN_CHANNELS = (2, 16, 32, 64, 256, 512)
UP_CHANNELS_OUT = (16, 32, 64, 128, 256)
UP_CHANNELS_IN = (48, 96, 192, 512, 512)


class _FoldedBNState:
    """Internal holder for folded BatchNorm skip scales outside ``nn.Module.parameters()``."""

    __slots__ = ("folded", "scales")

    def __init__(self) -> None:
        self.folded: bool = False
        self.scales: list[array] = []


def pad_or_crop_channels(x: array, target_channels: int) -> array:
    """Match ICON's ``pad_or_crop``: slice leading channels or zero-pad at channel start."""
    c = x.shape[-1]
    if c == target_channels:
        return x
    if c > target_channels:
        return x[..., :target_channels]
    return mx.pad(x, [(0, 0), (0, 0), (0, 0), (0, 0), (target_channels - c, 0)])


def polyphase_conv_transpose3d(layer: nn.ConvTranspose3d, x: array) -> array:
    """Exact ``ConvTranspose3d(k=4, s=2, p=1)`` via 8 polyphase ``conv3d(k=2, s=1)`` passes.

    Avoids MLX's multi-gigabyte ``conv_transpose3d`` workspace at 88^3 -> 176^3
    while producing outputs matching ``nn.ConvTranspose3d`` without inner-loop syncs.
    """
    n, d, h, w, _ = x.shape
    dtype = x.dtype
    weight = layer.weight if layer.weight.dtype == dtype else layer.weight.astype(dtype)
    bias = layer.bias if layer.bias.dtype == dtype else layer.bias.astype(dtype)
    c_out = weight.shape[0]
    xp = mx.pad(x, [(0, 0), (1, 1), (1, 1), (1, 1), (0, 0)])
    k_sel = (mx.array([3, 1], dtype=mx.int32), mx.array([2, 0], dtype=mx.int32))
    out_phases: list[array] = []
    for od in (0, 1):
        kd = k_sel[od]
        x_d = xp[:, od : od + d + 1, :, :, :]
        row_h: list[array] = []
        for oh in (0, 1):
            kh = k_sel[oh]
            x_dh = x_d[:, :, oh : oh + h + 1, :, :]
            row_w: list[array] = []
            for ow in (0, 1):
                kw = k_sel[ow]
                x_sub = x_dh[:, :, :, ow : ow + w + 1, :]
                w_sub = mx.take(mx.take(mx.take(weight, kd, axis=1), kh, axis=2), kw, axis=3)
                y_sub = mx.conv3d(x_sub, w_sub, stride=1, padding=0)
                row_w.append(y_sub)
            row_h.append(mx.stack(row_w, axis=4))
        out_phases.append(mx.stack(row_h, axis=3))
    out = mx.reshape(mx.stack(out_phases, axis=2), (n, d * 2, h * 2, w * 2, c_out))
    return out + bias


class TallUNet2(nn.Module):
    """Five-stage residual 3D U-Net predicting a ``(1, D, H, W, 3)`` FP32 displacement field."""

    def __init__(self, *, precision: Precision = "source-fp32") -> None:
        super().__init__()
        self._precision: Precision = parse_precision(precision)
        self._packed_cache = PackedWeightCache()
        self._bn_state = _FoldedBNState()
        self.downConvs = [
            nn.Conv3d(DOWN_CHANNELS[d], DOWN_CHANNELS[d + 1], kernel_size=3, stride=2, padding=1)
            for d in range(5)
        ]
        self.upConvs = [
            nn.ConvTranspose3d(
                UP_CHANNELS_IN[d], UP_CHANNELS_OUT[d], kernel_size=4, stride=2, padding=1
            )
            for d in range(5)
        ]
        self.batchNorms = [nn.BatchNorm(UP_CHANNELS_OUT[d], eps=1e-5) for d in range(5)]
        self.lastConv = nn.Conv3d(
            DOWN_CHANNELS[0] + UP_CHANNELS_OUT[0], 3, kernel_size=3, stride=1, padding=1
        )

    @property
    def precision(self) -> Precision:
        """Active precision tier (``'source-fp32'`` or ``'fast-fp16'``)."""
        return self._precision

    @property
    def batch_norms_folded(self) -> bool:
        """Whether eval-mode BatchNorm affine stats have been folded into ``upConvs``."""
        return self._bn_state.folded

    def fold_batch_norms(self) -> None:
        """Fold eval-mode ``batchNorms`` into ``upConvs`` and cached residual scales.

        In ``TallUNet2`` each ``batchNorms[depth]`` runs on ``y + up`` where ``y`` is
        ``upConvs[depth](leaky_relu(x))`` and ``up`` is the linear 2x upsample of ``x``.
        Folding ``scale = gamma / sqrt(var + eps)`` and ``shift = beta - mean * scale``
        into ``upConvs[depth]`` while scaling the residual skip by ``scale`` before
        upsampling reproduces ``BN(y + up)`` without touching the 8x-larger upsampled tensor.
        """
        if self._bn_state.folded:
            return
        target_dtype = mx.float16 if self._precision == "fast-fp16" else mx.float32
        scales: list[array] = []
        for depth in range(5):
            bn = self.batchNorms[depth]
            up = self.upConvs[depth]
            scale = bn.weight.astype(mx.float32) * mx.rsqrt(
                bn.running_var.astype(mx.float32) + bn.eps
            )
            shift = bn.bias.astype(mx.float32) - bn.running_mean.astype(mx.float32) * scale
            w_folded = up.weight.astype(mx.float32) * scale[:, None, None, None, None]
            b_folded = up.bias.astype(mx.float32) * scale + shift
            up.weight = w_folded.astype(target_dtype)
            up.bias = b_folded.astype(target_dtype)
            scales.append(scale.astype(target_dtype))
        if target_dtype == mx.float16:
            for conv in self.downConvs:
                conv.weight = conv.weight.astype(mx.float16)
                conv.bias = conv.bias.astype(mx.float16)
            self._packed_cache.drop(conv.weight for conv in self.downConvs)
        mx.eval(*scales)
        self._bn_state.scales = scales
        self._bn_state.folded = True

    def _conv3d(
        self,
        layer: nn.Conv3d,
        x: array,
        *,
        stride: int,
        activation: PackActivation = "none",
        leaky_slope: float = 0.01,
        output_scale: float = 1.0,
    ) -> array:
        dtype = x.dtype
        weight = layer.weight if layer.weight.dtype == dtype else layer.weight.astype(dtype)
        bias_fp32 = layer.bias if layer.bias.dtype == mx.float32 else layer.bias.astype(mx.float32)
        spatial = (int(x.shape[1]), int(x.shape[2]), int(x.shape[3]))
        in_ch = int(x.shape[-1])
        out_ch = int(weight.shape[0])
        bits = 16 if dtype == mx.float16 else 32
        fused = activation != "none"
        if (
            nax_available(mx)
            and nax_eligible(weight, layout="ndhwc")
            and nax_conv3d_beneficial(
                spatial, in_ch, out_ch, stride=stride, fused=fused, dtype_bits=bits
            )
        ):
            packed = self._packed_cache.get(weight, layout="ndhwc", dtype=dtype, mx=mx)
            return nax_conv3d(
                x,
                packed,
                bias_fp32,
                layout="ndhwc",
                activation=activation,
                leaky_slope=leaky_slope,
                stride=stride,
                output_scale=output_scale,
                mx=mx,
            )
        inp = nn.leaky_relu(x, negative_slope=leaky_slope) if activation == "leaky_relu" else x
        bias = layer.bias if layer.bias.dtype == dtype else layer.bias.astype(dtype)
        y = mx.conv3d(inp, weight, stride=stride, padding=1) + bias
        return y * output_scale if output_scale != 1.0 else y

    def __call__(self, image_a: array, image_b: array) -> array:
        compute_dtype = mx.float16 if self._precision == "fast-fp16" else mx.float32
        x = mx.concatenate([image_a, image_b], axis=-1)
        if x.dtype != compute_dtype:
            x = x.astype(compute_dtype)
        skips: list[array | None] = []
        for depth in range(5):
            skips.append(x)
            y = self._conv3d(
                self.downConvs[depth],
                x,
                stride=2,
                activation="leaky_relu",
                leaky_slope=0.01,
            )
            pooled = pad_or_crop_channels(avg_pool3d_ceil2(x), y.shape[-1])
            x = y + pooled
            if depth <= 1:
                mx.eval(x)
        for depth in reversed(range(5)):
            y = polyphase_conv_transpose3d(
                self.upConvs[depth], nn.leaky_relu(x, negative_slope=0.01)
            )
            if self._bn_state.folded:
                scale = self._bn_state.scales[depth]
                if scale.dtype != compute_dtype:
                    scale = scale.astype(compute_dtype)
                up = trilinear_upsample_2x(pad_or_crop_channels(x, y.shape[-1]) * scale)
                x = y + up
            else:
                up = trilinear_upsample_2x(pad_or_crop_channels(x, y.shape[-1]))
                summed = y + up
                if summed.dtype != mx.float32:
                    summed = summed.astype(mx.float32)
                n, d, h, w, c = summed.shape
                x = mx.reshape(
                    self.batchNorms[depth](mx.reshape(summed, (n, d * h * w, c))),
                    (n, d, h, w, c),
                )
                if x.dtype != compute_dtype:
                    x = x.astype(compute_dtype)
            skip = skips[depth]
            skips[depth] = None
            assert skip is not None
            x = x[:, : skip.shape[1], : skip.shape[2], : skip.shape[3], :]
            x = mx.concatenate([x, skip], axis=-1)
            if depth <= 1:
                mx.eval(x)
        # Keep final displacement prediction and subsequent warp composition in FP32.
        x_fp32 = x if x.dtype == mx.float32 else x.astype(mx.float32)
        out = self._conv3d(self.lastConv, x_fp32, stride=1, output_scale=0.1)
        mx.eval(out)
        return out


class FunctionFromVectorField(nn.Module):
    """Wrap one ``TallUNet2`` into a coordinate transformation ``coords -> coords + u(coords)``."""

    def __init__(self, *, precision: Precision = "source-fp32") -> None:
        super().__init__()
        self.net = TallUNet2(precision=precision)

    def fold_batch_norms(self) -> None:
        """Fold eval-mode BatchNorms in the inner ``TallUNet2``."""
        self.net.fold_batch_norms()

    def predict(self, image_a: array, image_b: array) -> Callable[[array, bool], array]:
        disp = self.net(image_a, image_b)
        mx.eval(disp)

        def transform(coords: array, is_identity: bool = False) -> array:
            coords_fp32 = coords if coords.dtype == mx.float32 else coords.astype(mx.float32)
            if is_identity and coords_fp32.shape == disp.shape:
                return coords_fp32 + disp
            return coords_fp32 + grid_sample_3d_border(disp, coords_fp32, mode="bilinear")

        return transform


class DownsampleRegistration(nn.Module):
    """Run an inner registration module at half spatial resolution via ``avg_pool3d(ceil=True)``."""

    def __init__(self, net: FunctionFromVectorField | TwoStepRegistration) -> None:
        super().__init__()
        self.net = net

    def fold_batch_norms(self) -> None:
        """Fold eval-mode BatchNorms in the wrapped registration module."""
        self.net.fold_batch_norms()

    def predict(self, image_a: array, image_b: array) -> Callable[[array, bool], array]:
        return self.net.predict(avg_pool3d_ceil2(image_a), avg_pool3d_ceil2(image_b))


class TwoStepRegistration(nn.Module):
    """Compose coarse transform ``phi`` with residual transform ``psi`` on ``image_a o phi``."""

    def __init__(
        self,
        net_phi: DownsampleRegistration | TwoStepRegistration,
        net_psi: FunctionFromVectorField,
        shape: tuple[int, int, int],
    ) -> None:
        super().__init__()
        self.netPhi = net_phi
        self.netPsi = net_psi
        self._shape = shape

    def fold_batch_norms(self) -> None:
        """Fold eval-mode BatchNorms in both coarse and residual stages."""
        self.netPhi.fold_batch_norms()
        self.netPsi.fold_batch_norms()

    def predict(self, image_a: array, image_b: array) -> Callable[[array, bool], array]:
        ident = identity_grid_3d(self._shape)
        phi = self.netPhi.predict(image_a, image_b)
        warped_a = grid_sample_3d_border(image_a, phi(ident, True), mode="bilinear")
        mx.eval(warped_a)
        psi = self.netPsi.predict(warped_a, image_b)

        def composed(coords: array, is_identity: bool = False) -> array:
            inner = psi(coords, is_identity)
            mx.eval(inner)
            outer = phi(inner, False)
            mx.eval(outer)
            return outer

        return composed


class UniGradICONNet(nn.Module):
    """Four-step multi-scale ``uniGradICON`` / ``multiGradICON`` registration network."""

    def __init__(self, *, precision: Precision = "source-fp32") -> None:
        super().__init__()
        tier = parse_precision(precision)
        self._precision: Precision = tier
        # Shapes: 175 -> 88 -> 44
        s0 = FunctionFromVectorField(precision=tier)
        s1 = TwoStepRegistration(
            DownsampleRegistration(s0),
            FunctionFromVectorField(precision=tier),
            (88, 88, 88),
        )
        s2 = TwoStepRegistration(
            DownsampleRegistration(s1),
            FunctionFromVectorField(precision=tier),
            NETWORK_SHAPE,
        )
        self.regis_net = TwoStepRegistration(
            s2, FunctionFromVectorField(precision=tier), NETWORK_SHAPE
        )

    @property
    def precision(self) -> Precision:
        """Active precision tier (``'source-fp32'`` or ``'fast-fp16'``)."""
        return self._precision

    def fold_batch_norms(self) -> None:
        """Fold eval-mode BatchNorms across all four ``TallUNet2`` sub-networks."""
        self.regis_net.fold_batch_norms()

    def predict_phi(self, moving_175: array, fixed_175: array) -> array:
        """Compute normalized coordinate map ``phi_AB`` ``(1, 175, 175, 175, 3)`` in ``[0, 1]^3``.

        Sampling ``moving_175`` at ``phi_AB`` warps ``moving_175`` into ``fixed_175``'s grid.
        """
        ident = identity_grid_3d(NETWORK_SHAPE)
        transform = self.regis_net.predict(moving_175, fixed_175)
        phi = transform(ident, True)
        mx.eval(phi)
        return phi


def load_weights(
    weights_file: Path, *, precision: Precision = "source-fp32"
) -> UniGradICONNet:
    """Load converted SafeTensors weights into an eval-mode ``UniGradICONNet`` with folded BN."""
    tier = parse_precision(precision)
    if not weights_file.is_file():
        raise AssetNotReadyError(f"uniGradICON weights file is missing: {weights_file}")
    apply_cache_limit(mx)
    loaded = mx.load(str(weights_file))
    if not isinstance(loaded, dict):
        raise AssetNotReadyError(f"Expected a tensor mapping in {weights_file}")
    mapped: list[tuple[str, array]] = []
    for raw_key, tensor in loaded.items():
        if raw_key.endswith(".num_batches_tracked"):
            continue
        key = raw_key if raw_key.startswith("regis_net.") else f"regis_net.{raw_key}"
        arr = tensor.astype(mx.float32)
        mapped.append((key, arr))
    model = UniGradICONNet(precision=tier)
    model.eval()
    model.load_weights(mapped, strict=True)
    model.fold_batch_norms()
    mx.eval(model.parameters())
    return model
