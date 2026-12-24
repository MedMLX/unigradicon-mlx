"""MedMLX runner, preprocessing, NIfTI warping, and declarations for uniGradICON & multiGradICON."""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Literal, NotRequired, Protocol, TypedDict, cast

import nibabel as nib
import numpy as np
from medmlx_core.declarations import EstimateImage, ModelDeclaration
from medmlx_core.errors import AssetNotReadyError, InvalidInputError
from medmlx_core.files import PathLike, input_file, output_targets, publish
from medmlx_core.geometry import same_grid
from medmlx_core.outputs import Artifact, artifact
from medmlx_core.outputs import RunResult as _RunResult
from medmlx_core.runtime import bounded_cache_limit, import_mlx
from medmlx_core.timing import measure_stage
from medmlx_core.transforms import axis_codes, orient
from medmlx_core.volumes import Volume, read_volume, save_nifti, write_like
from medmlx_core.weights import model_folder, weights_revision
from numpy.typing import NDArray

from unigradicon_mlx.precision import Precision, parse_precision

if TYPE_CHECKING:
    from mlx.core import array

    from unigradicon_mlx.model import UniGradICONNet

Modality = Literal["ct", "mri"]
Variant = Literal["unigradicon", "multigradicon"]


class _VectorFieldHeader(Protocol):
    """The part of a NiBabel NIfTI-1 header set for the displacement field."""

    def set_data_dtype(self, datatype: type[np.float32]) -> None: ...
    def set_intent(self, code: str) -> None: ...
    def set_xyzt_units(self, xyz: str) -> None: ...


class _VectorFieldImage(Protocol):
    """The part of a NiBabel NIfTI-1 image set for the displacement field."""

    @property
    def header(self) -> _VectorFieldHeader: ...
    def set_qform(self, affine: NDArray[np.float64], code: int) -> None: ...
    def set_sform(self, affine: NDArray[np.float64], code: int) -> None: ...


class Details(TypedDict):
    """Run metadata returned in ``RunResult["details"]``."""

    weights_revision: str | None
    backend: Literal["metal"]
    precision: Precision
    variant: Variant
    moving_modality: Modality
    fixed_modality: Modality
    fixed_shape: list[int]
    moving_shape: list[int]
    mean_displacement_mm: float
    max_displacement_mm: float
    warped_segmentation: NotRequired[bool]


type RunResult = _RunResult[Details]


@dataclass(frozen=True, slots=True)
class _PreparedRegistration:
    moving_modality: Modality
    fixed_modality: Modality
    moving_img: Volume[np.float32]
    fixed_img: Volume[np.float32]
    moving_zyx: NDArray[np.float32]
    fixed_zyx: NDArray[np.float32]
    moving_affine: NDArray[np.float64]
    fixed_affine: NDArray[np.float64]
    mov_norm: NDArray[np.float32]
    fix_norm: NDArray[np.float32]
    segmentation_zyx: NDArray[np.float32] | None
    targets: dict[str, Path]


def _prepare_registration_inputs(
    variant: Variant,
    *,
    moving_path: PathLike,
    fixed_path: PathLike,
    output_dir: PathLike,
    moving_modality: Modality,
    fixed_modality: Modality,
    moving_segmentation_path: PathLike | None,
    overwrite: bool,
) -> _PreparedRegistration:
    _validate_modalities(variant, moving_modality, fixed_modality)
    moving_file = _nifti_file("moving_path", moving_path)
    fixed_file = _nifti_file("fixed_path", fixed_path)
    segmentation_file = (
        _nifti_file("moving_segmentation_path", moving_segmentation_path)
        if moving_segmentation_path is not None
        else None
    )
    reserved = {
        "warped_moving": "warped_moving.nii.gz",
        "displacement_field": "displacement_field.nii.gz",
    }
    if segmentation_file is not None:
        reserved["warped_segmentation"] = "warped_segmentation.nii.gz"
    inputs = [moving_file, fixed_file] + (
        [segmentation_file] if segmentation_file is not None else []
    )
    targets = output_targets(output_dir, reserved, overwrite=overwrite, inputs=inputs)

    moving_img, moving_zyx = _load_3d_nifti(moving_file, "moving_path")
    fixed_img, fixed_zyx = _load_3d_nifti(fixed_file, "fixed_path")
    raw_moving_affine = np.asarray(moving_img.affine, dtype=np.float64)
    fixed_affine = np.asarray(fixed_img.affine, dtype=np.float64)
    moving_affine = raw_moving_affine
    segmentation_xyz = (
        _moving_labels_xyz(segmentation_file, moving_img)
        if segmentation_file is not None
        else None
    )
    moving_codes = axis_codes(raw_moving_affine)
    fixed_codes = axis_codes(fixed_affine)
    if moving_codes != fixed_codes:
        oriented_moving, moving_affine = orient(
            moving_img.data[None], raw_moving_affine, fixed_codes,
        )
        moving_zyx = np.ascontiguousarray(
            np.asarray(oriented_moving[0], dtype=np.float32).transpose(2, 1, 0)
        )
        if segmentation_xyz is not None:
            oriented_seg, _ = orient(
                segmentation_xyz[None], raw_moving_affine, fixed_codes,
            )
            segmentation_xyz = np.ascontiguousarray(oriented_seg[0], dtype=np.float32)
    segmentation_zyx = (
        np.ascontiguousarray(segmentation_xyz.transpose(2, 1, 0), dtype=np.float32)
        if segmentation_xyz is not None
        else None
    )
    mov_norm = preprocess_intensity(moving_zyx, moving_modality)
    fix_norm = preprocess_intensity(fixed_zyx, fixed_modality)
    return _PreparedRegistration(
        moving_modality=moving_modality,
        fixed_modality=fixed_modality,
        moving_img=moving_img,
        fixed_img=fixed_img,
        moving_zyx=moving_zyx,
        fixed_zyx=fixed_zyx,
        moving_affine=moving_affine,
        fixed_affine=fixed_affine,
        mov_norm=mov_norm,
        fix_norm=fix_norm,
        segmentation_zyx=segmentation_zyx,
        targets=targets,
    )


def preprocess_intensity(
    volume_zyx: NDArray[np.float32], modality: Modality
) -> NDArray[np.float32]:
    """Normalize a 3D volume to ``[0, 1]`` using uniGradICON's CT or MRI intensity window."""
    if modality == "ct":
        low, high = -1000.0, 1000.0
    elif modality == "mri":
        # Upstream's quantile is torch.kthvalue at k = int(0.99 * n): an order statistic.
        flat = volume_zyx.reshape(-1)
        k = max(1, min(int(0.99 * flat.size), flat.size))
        low = float(np.min(flat))
        high = float(np.partition(flat, k - 1)[k - 1])
        if high <= low:
            raise InvalidInputError("MRI input volume has constant intensity")
    else:
        raise InvalidInputError(f"modality must be 'ct' or 'mri', got {modality!r}")
    clamped = np.clip(volume_zyx, low, high)
    normalized = ((clamped - low) / (high - low)).astype(np.float32)
    if float(np.max(normalized)) == float(np.min(normalized)):
        raise InvalidInputError(f"{modality.upper()} volume is constant after normalization")
    return normalized


def _check_nifti_suffix(role: str, value: object) -> None:
    """Require a ``.nii`` or ``.nii.gz`` file name without touching the filesystem."""
    if not isinstance(value, str | Path):
        raise InvalidInputError(f"{role} must be a path")
    path = Path(value)
    if not path.name.lower().endswith((".nii", ".nii.gz")):
        raise InvalidInputError(f"{role} must be a .nii or .nii.gz file: {path}")


def _nifti_file(role: str, value: PathLike) -> Path:
    path = input_file(role, value)
    _check_nifti_suffix(role, path)
    return path


def _load_3d_nifti(path: Path, role: str) -> tuple[Volume[np.float32], NDArray[np.float32]]:
    vol = read_volume(path, role=role, dtype=np.float32)
    # Transpose NIfTI (X, Y, Z) to ICON's (Z, Y, X) array order.
    zyx = np.ascontiguousarray(np.asarray(vol.data, dtype=np.float32).transpose(2, 1, 0))
    return vol, zyx


def _validate_modalities(
    variant: Variant, moving_modality: Modality, fixed_modality: Modality,
) -> None:
    if moving_modality not in ("ct", "mri") or fixed_modality not in ("ct", "mri"):
        raise InvalidInputError("moving_modality and fixed_modality must be 'ct' or 'mri'")
    if variant == "unigradicon" and moving_modality != fixed_modality:
        raise InvalidInputError(
            "unigradicon is unimodal and requires moving_modality == fixed_modality; "
            "use multigradicon for cross-modality registration"
        )


def _moving_labels_xyz(path: Path, moving: Volume[np.float32]) -> NDArray[np.float32]:
    """Check labels in source precision and return exact float32 voxels in (X, Y, Z) order."""
    volume = read_volume(path, role="moving_segmentation_path", dtype=None)
    if not same_grid(
        volume.data.shape, volume.affine, moving.data.shape, moving.affine, atol_mm=1e-4
    ):
        raise InvalidInputError("moving_segmentation_path must share moving_path's voxel grid")
    labels = volume.data
    if (
        labels.min() < 0
        or labels.max() > 65535
        or (labels.dtype.kind == "f" and np.any(labels != np.rint(labels)))
    ):
        raise InvalidInputError("moving_segmentation_path must hold integer labels from 0 to 65535")
    return np.ascontiguousarray(labels, dtype=np.float32)


# Fixed-grid slices resampled per step; bounds the MLX temporaries for large scans.
_SLAB = 8
# Freed MLX buffers kept for reuse during a run. Without a cap the cache holds several
# times the active 175^3 activations and the process footprint triples.
_CACHE_LIMIT = 512 * 1024**2


# NIfTI vector images store ITK's LPS components; flip RAS x and y to match.
_RAS_TO_LPS = np.array([-1.0, -1.0, 1.0], dtype=np.float32)


def _network_coordinates(n_network: int, n_image: int) -> NDArray[np.float32]:
    """Network-grid coordinate of each image voxel center.

    Upstream's ``resampling_transform`` aligns the network and image extents, so image index
    ``j`` sits at network coordinate ``(n_network / n_image) * (j + 0.5) - 0.5``.
    """
    index = np.arange(n_image, dtype=np.float64)
    return ((index + 0.5) * (n_network / n_image) - 0.5).astype(np.float32)


def _interpolate_axis(values: array, axis: int, coordinates: NDArray[np.float32]) -> array:
    """Linearly interpolate ``values`` along ``axis`` at clamped continuous coordinates."""
    mx = import_mlx()
    size = values.shape[axis]
    coords = mx.clip(mx.array(coordinates), 0.0, float(size - 1))
    i0 = mx.floor(coords).astype(mx.int32)
    i1 = mx.minimum(i0 + 1, size - 1)
    shape = [1] * values.ndim
    shape[axis] = coordinates.shape[0]
    w1 = mx.reshape(coords - i0.astype(mx.float32), tuple(shape))
    return mx.take(values, i0, axis=axis) * (1.0 - w1) + mx.take(values, i1, axis=axis) * w1


def _sample(
    flat: array,
    shape: tuple[int, int, int],
    index: tuple[array, array, array],
    *,
    nearest: bool,
) -> array:
    """Sample a ``(Z*Y*X,)`` volume like ITK's ResampleImageFilter with a zero default value.

    Continuous indices outside ``[-0.5, N - 0.5)`` give 0. Inside, linear interpolation
    clamps neighbors to the border and nearest-neighbor rounds half up, as ITK does.
    """
    mx = import_mlx()
    dims = [float(size) for size in shape]
    inside = mx.ones(index[0].shape, dtype=mx.bool_)
    clamped: list[array] = []
    for coordinate, size in zip(index, dims, strict=True):
        inside = inside & (coordinate >= -0.5) & (coordinate < size - 0.5)
        clamped.append(mx.clip(coordinate, 0.0, size - 1.0))
    cz, cy, cx = clamped
    _, ny, nx = shape
    if nearest:
        iz, iy, ix = (mx.floor(c + 0.5).astype(mx.int32) for c in (cz, cy, cx))
        values = flat[(iz * ny + iy) * nx + ix]
        return mx.where(inside, values, mx.zeros_like(values))
    z0, y0, x0 = (mx.floor(c).astype(mx.int32) for c in (cz, cy, cx))
    z1 = mx.minimum(z0 + 1, shape[0] - 1)
    y1 = mx.minimum(y0 + 1, ny - 1)
    x1 = mx.minimum(x0 + 1, nx - 1)
    wz, wy, wx = cz - z0.astype(mx.float32), cy - y0.astype(mx.float32), cx - x0.astype(mx.float32)

    def plane(z: array) -> array:
        row0 = flat[(z * ny + y0) * nx + x0] * (1 - wx) + flat[(z * ny + y0) * nx + x1] * wx
        row1 = flat[(z * ny + y1) * nx + x0] * (1 - wx) + flat[(z * ny + y1) * nx + x1] * wx
        return row0 * (1 - wy) + row1 * wy

    values = plane(z0) * (1 - wz) + plane(z1) * wz
    return mx.where(inside, values, mx.zeros_like(values))


def resample_on_fixed_grid(
    phi_175: array,
    moving_zyx: NDArray[np.float32],
    segmentation_zyx: NDArray[np.float32] | None,
    fixed_shape_zyx: tuple[int, int, int],
    moving_affine: NDArray[np.float64],
    fixed_affine: NDArray[np.float64],
) -> tuple[NDArray[np.float32], NDArray[np.float32] | None, NDArray[np.float32], float, float]:
    """Warp the moving image (and segmentation) onto the fixed grid, as upstream ITK does.

    Upstream composes ``phi_AB`` with the two extent-aligning ``resampling_transform``s, so
    fixed index ``j`` maps to network coordinate ``p``, gains the network displacement
    ``u(p) = (phi - id) * (n - 1)`` (linearly interpolated), and lands on moving index
    ``(N_moving / n) * (p + u + 0.5) - 0.5``. Returns the warped image and segmentation in
    ``(Z, Y, X)``, the LPS displacement in mm ``(Z, Y, X, 3)`` with components ``(x, y, z)``
    (moving point = fixed point + displacement), and the mean and max displacement norms.
    """
    mx = import_mlx()

    from unigradicon_mlx.ops import identity_grid_3d

    network = phi_175.shape[1:4]
    scale = mx.array([float(size - 1) for size in network], dtype=mx.float32)
    displacement = (phi_175[0] - identity_grid_3d((network[0], network[1], network[2]))[0]) * scale
    mx.eval(displacement)
    fz, fy, fx = fixed_shape_zyx
    moving_shape = (moving_zyx.shape[0], moving_zyx.shape[1], moving_zyx.shape[2])
    pz = _network_coordinates(network[0], fz)
    py_coords = _network_coordinates(network[1], fy)
    px_coords = _network_coordinates(network[2], fx)
    py = mx.array(py_coords)[None, :, None]
    px = mx.array(px_coords)[None, None, :]
    ratio = [moving_shape[axis] / network[axis] for axis in range(3)]
    moving_flat = mx.array(moving_zyx.reshape(-1))
    segmentation_flat = (
        mx.array(segmentation_zyx.reshape(-1)) if segmentation_zyx is not None else None
    )
    m_rot = mx.array(moving_affine[:3, :3].astype(np.float32))
    m_off = mx.array(moving_affine[:3, 3].astype(np.float32))
    f_rot = mx.array(fixed_affine[:3, :3].astype(np.float32))
    f_off = mx.array(fixed_affine[:3, 3].astype(np.float32))
    lps = mx.array(_RAS_TO_LPS)
    jy = mx.arange(fy, dtype=mx.float32)[None, :, None]
    jx = mx.arange(fx, dtype=mx.float32)[None, None, :]

    warped = np.empty(fixed_shape_zyx, dtype=np.float32)
    segmentation = (
        np.empty(fixed_shape_zyx, dtype=np.float32) if segmentation_flat is not None else None
    )
    field = np.empty((*fixed_shape_zyx, 3), dtype=np.float32)
    norm_sum = 0.0
    norm_max = 0.0
    for z_start in range(0, fz, _SLAB):
        z_stop = min(z_start + _SLAB, fz)
        slab = _interpolate_axis(displacement, 0, pz[z_start:z_stop])
        slab = _interpolate_axis(slab, 1, py_coords)
        slab = _interpolate_axis(slab, 2, px_coords)
        pz_slab = mx.array(pz[z_start:z_stop])[:, None, None]
        index = (
            ratio[0] * (pz_slab + slab[..., 0] + 0.5) - 0.5,
            ratio[1] * (py + slab[..., 1] + 0.5) - 0.5,
            ratio[2] * (px + slab[..., 2] + 0.5) - 0.5,
        )
        warped_slab = _sample(moving_flat, moving_shape, index, nearest=False)
        segmentation_slab = (
            _sample(segmentation_flat, moving_shape, index, nearest=True)
            if segmentation_flat is not None
            else None
        )
        moving_xyz = mx.stack([index[2], index[1], index[0]], axis=-1)
        jz = mx.arange(z_start, z_stop, dtype=mx.float32)[:, None, None]
        grid = (z_stop - z_start, fy, fx)
        fixed_xyz = mx.stack(
            [mx.broadcast_to(jx, grid), mx.broadcast_to(jy, grid), mx.broadcast_to(jz, grid)],
            axis=-1,
        )
        moving_ras = moving_xyz @ m_rot.T + m_off
        fixed_ras = fixed_xyz @ f_rot.T + f_off
        vectors = (moving_ras - fixed_ras) * lps
        norms = mx.sqrt(mx.sum(vectors * vectors, axis=-1))
        slab_sum, slab_max = mx.sum(norms), mx.max(norms)
        outputs = [warped_slab, vectors, slab_sum, slab_max]
        if segmentation_slab is not None:
            outputs.append(segmentation_slab)
        mx.eval(*outputs)
        warped[z_start:z_stop] = np.asarray(warped_slab)
        field[z_start:z_stop] = np.asarray(vectors)
        if segmentation is not None and segmentation_slab is not None:
            segmentation[z_start:z_stop] = np.asarray(segmentation_slab)
        norm_sum += float(np.asarray(slab_sum, dtype=np.float64))
        norm_max = max(norm_max, float(np.asarray(slab_max, dtype=np.float64)))
    mean = norm_sum / float(fz * fy * fx)
    return warped, segmentation, field, mean, norm_max


def _open_network(
    variant: Variant, *, weights_path: PathLike | None, precision: Precision,
) -> tuple[Path, str | None, UniGradICONNet]:
    if weights_path is None:
        import_mlx()
    folder = model_folder(variant, weights_path)
    revision = weights_revision(folder)
    weights_file = folder / f"{variant}.safetensors"
    if not weights_file.is_file():
        raise AssetNotReadyError(f"{variant} weights file is missing: {weights_file}")
    with measure_stage("loading"):
        from unigradicon_mlx.model import load_weights

        net = load_weights(weights_file, precision=precision)
    return folder, revision, net


def _execute_prepared(
    net: UniGradICONNet,
    *,
    variant: Variant,
    precision: Precision,
    revision: str | None,
    prepared: _PreparedRegistration,
) -> RunResult:
    mx = import_mlx()

    from unigradicon_mlx.model import NETWORK_SHAPE
    from unigradicon_mlx.ops import trilinear_resize_3d

    with bounded_cache_limit(mx, _CACHE_LIMIT):
        with measure_stage("preprocessing"):
            mov_175 = trilinear_resize_3d(
                mx.array(prepared.mov_norm)[None, ..., None],
                NETWORK_SHAPE,
                align_corners=False,
            )
            fix_175 = trilinear_resize_3d(
                mx.array(prepared.fix_norm)[None, ..., None],
                NETWORK_SHAPE,
                align_corners=False,
            )
            mx.eval(mov_175, fix_175)

        with measure_stage("inference"):
            phi_175 = net.predict_phi(mov_175, fix_175)
            del mov_175, fix_175
            fixed_shape_zyx = (
                prepared.fixed_zyx.shape[0],
                prepared.fixed_zyx.shape[1],
                prepared.fixed_zyx.shape[2],
            )
            warped_zyx, warped_segmentation_zyx, field_zyx, mean_mm, max_mm = (
                resample_on_fixed_grid(
                    phi_175,
                    prepared.moving_zyx,
                    prepared.segmentation_zyx,
                    fixed_shape_zyx,
                    prepared.moving_affine,
                    prepared.fixed_affine,
                )
            )

    fixed_img = prepared.fixed_img
    moving_img = prepared.moving_img
    targets = prepared.targets
    fixed_affine = prepared.fixed_affine
    warped_xyz = np.ascontiguousarray(warped_zyx.transpose(2, 1, 0), dtype=np.float32)
    # ITK's NIfTI vector layout: (X, Y, Z, 1, 3) with LPS components and intent "vector".
    field_xyz = np.ascontiguousarray(field_zyx.transpose(2, 1, 0, 3)[:, :, :, None, :])
    field_img = nib.Nifti1Image(field_xyz, fixed_affine)
    field_view = cast(_VectorFieldImage, field_img)
    field_view.header.set_data_dtype(np.float32)
    field_view.header.set_intent("vector")
    field_view.header.set_xyzt_units("mm")
    field_view.set_qform(fixed_affine, code=1)
    field_view.set_sform(fixed_affine, code=1)

    def _write_warped(p: Path) -> None:
        write_like(p, warped_xyz, fixed_img, dtype=np.float32)

    def _write_field(p: Path) -> None:
        save_nifti(field_img, p)

    writes: dict[Path, Callable[[Path], None]] = {
        targets["warped_moving"]: _write_warped,
        targets["displacement_field"]: _write_field,
    }
    artifacts: dict[str, Artifact] = {
        "warped_moving": artifact(
            kind="registered_image", coordinate_space="image_physical", grid_of="fixed_path"
        ),
        "displacement_field": artifact(
            kind="transform",
            coordinate_space="image_physical",
            grid_of="fixed_path",
            units="mm",
        ),
    }
    if warped_segmentation_zyx is not None and "warped_segmentation" in targets:
        max_label = int(np.max(warped_segmentation_zyx)) if warped_segmentation_zyx.size else 0
        label_dtype: type[np.uint8] | type[np.uint16] = (
            np.uint8 if max_label <= 255 else np.uint16
        )
        warped_segmentation_xyz = np.ascontiguousarray(
            warped_segmentation_zyx.transpose(2, 1, 0), dtype=label_dtype
        )

        def _write_segmentation(p: Path) -> None:
            write_like(p, warped_segmentation_xyz, fixed_img, dtype=label_dtype)

        writes[targets["warped_segmentation"]] = _write_segmentation
        artifacts["warped_segmentation"] = artifact(
            kind="label_map",
            coordinate_space="image_physical",
            grid_of="fixed_path",
            labels=[],
        )

    with measure_stage("writing"):
        publish(writes)

    details: Details = {
        "weights_revision": revision,
        "backend": "metal",
        "precision": precision,
        "variant": variant,
        "moving_modality": prepared.moving_modality,
        "fixed_modality": prepared.fixed_modality,
        "fixed_shape": list(fixed_img.data.shape),
        "moving_shape": list(moving_img.data.shape),
        "mean_displacement_mm": round(mean_mm, 3),
        "max_displacement_mm": round(max_mm, 3),
    }
    if warped_segmentation_zyx is not None:
        details["warped_segmentation"] = True
    return {
        "outputs": {role: path.as_posix() for role, path in targets.items()},
        "artifacts": artifacts,
        "details": details,
    }


class RegistrationModel:
    """Reusable uniGradICON or multiGradICON model keeping weights resident on Metal."""

    def __init__(
        self,
        variant: Variant,
        *,
        weights_path: PathLike | None = None,
        precision: Precision = "source-fp32",
    ) -> None:
        self._variant: Variant = variant
        self._precision: Precision = parse_precision(precision)
        self._folder, self._revision, net = _open_network(
            variant, weights_path=weights_path, precision=self._precision
        )
        self._net: UniGradICONNet | None = net

    def run(
        self,
        *,
        moving_path: PathLike,
        fixed_path: PathLike,
        output_dir: PathLike,
        moving_modality: Modality,
        fixed_modality: Modality,
        moving_segmentation_path: PathLike | None = None,
        overwrite: bool = False,
    ) -> RunResult:
        """Register ``moving_path`` to ``fixed_path`` and write warped NIfTI outputs."""
        net = self._net
        if net is None:
            raise RuntimeError(f"{self._variant} model is closed")
        with measure_stage("preprocessing"):
            prepared = _prepare_registration_inputs(
                self._variant,
                moving_path=moving_path,
                fixed_path=fixed_path,
                output_dir=output_dir,
                moving_modality=moving_modality,
                fixed_modality=fixed_modality,
                moving_segmentation_path=moving_segmentation_path,
                overwrite=overwrite,
            )
        return _execute_prepared(
            net,
            variant=self._variant,
            precision=self._precision,
            revision=self._revision,
            prepared=prepared,
        )

    def close(self) -> None:
        """Release registration weights and clear the MLX cache."""
        if self._net is not None:
            mx = import_mlx()

            self._net = None
            mx.clear_cache()

    def __enter__(self) -> RegistrationModel:
        return self

    def __exit__(self, *args: object) -> None:
        self.close()


def _valid_3d_shape(shape: Sequence[int]) -> tuple[int, int, int] | None:
    """Return a positive 3D shape tuple or ``None`` if invalid."""
    if len(shape) != 3:
        return None
    dims = tuple(shape)
    if any(type(dim) is not int or dim < 1 for dim in dims):
        return None
    return (dims[0], dims[1], dims[2])


def validate_unigradicon_arguments(
    *, moving_modality: Modality, fixed_modality: Modality,
    precision: Precision = "source-fp32", **_: object,
) -> None:
    """Validate modalities before the worker reads either volume."""
    parse_precision(precision)
    _validate_modalities("unigradicon", moving_modality, fixed_modality)


def validate_multigradicon_arguments(
    *, moving_modality: Modality, fixed_modality: Modality,
    precision: Precision = "source-fp32", **_: object,
) -> None:
    """Validate modalities before the worker reads either volume."""
    parse_precision(precision)
    _validate_modalities("multigradicon", moving_modality, fixed_modality)


def estimate_peak_bytes(
    *,
    arguments: Mapping[str, object],
    images: Sequence[EstimateImage],
    device: Mapping[str, object] | None = None,
    reference_peak_bytes: int | None = None,
) -> int | None:
    """Estimate MLX peak bytes from the 175^3 working set plus full-grid MLX buffers."""
    _ = device
    if (
        reference_peak_bytes is None
        or type(reference_peak_bytes) is not int
        or reference_peak_bytes < 1
    ):
        return None
    if arguments.get("weights_path") is not None:
        return None
    by_param: dict[str, list[EstimateImage]] = {}
    for item in images:
        by_param.setdefault(item["parameter"], []).append(item)
    moving_list = by_param.get("moving_path", [])
    fixed_list = by_param.get("fixed_path", [])
    if len(moving_list) != 1 or len(fixed_list) != 1:
        return None
    moving_shape = _valid_3d_shape(moving_list[0]["shape"])
    fixed_shape = _valid_3d_shape(fixed_list[0]["shape"])
    if moving_shape is None or fixed_shape is None:
        return None
    moving_voxels = math.prod(moving_shape)
    fixed_voxels = math.prod(fixed_shape)
    extra_voxels = moving_voxels + fixed_voxels
    if arguments.get("moving_segmentation_path") is not None:
        seg_list = by_param.get("moving_segmentation_path", [])
        if len(seg_list) > 1:
            return None
        if len(seg_list) == 1:
            seg_shape = _valid_3d_shape(seg_list[0]["shape"])
            if seg_shape is None or seg_shape != moving_shape:
                return None
        extra_voxels += moving_voxels
    # Full-resolution float32 arrays materialized on MLX during resize and warping.
    return reference_peak_bytes + 4 * extra_voxels


def _make_declaration(
    variant: Variant, module_name: str, *, label: str, summary: str
) -> ModelDeclaration:
    return {
        "id": variant,
        "label": label,
        "task": "correspondence",
        "run": f"{module_name}:run",
        "validate_arguments": f"unigradicon_mlx.medmlx:validate_{variant}_arguments",
        "estimate_peak_bytes": "unigradicon_mlx.medmlx:estimate_peak_bytes",
        "cohort": f"{module_name}:load_model",
        "peak_memory_gb": 3.95,
        "summary": summary,
        "input_requirements": [
            {
                "images": {
                    "moving_path": {"modality": moving.upper()},
                    "fixed_path": {"modality": fixed.upper()},
                },
                "arguments": {"moving_modality": moving, "fixed_modality": fixed},
                "same_grid": False,
            }
            for moving in ("ct", "mri")
            for fixed in ("ct", "mri")
            if moving == fixed or variant == "multigradicon"
        ],
        "example_arguments": {
            "moving_path": "moving.nii.gz",
            "fixed_path": "fixed.nii.gz",
            "output_dir": f"{variant}_out",
            "moving_modality": "ct",
            "fixed_modality": "mri" if variant == "multigradicon" else "ct",
        },
    }


def run_variant(
    variant: Variant,
    *,
    moving_path: PathLike,
    fixed_path: PathLike,
    output_dir: PathLike,
    moving_modality: Modality,
    fixed_modality: Modality,
    moving_segmentation_path: PathLike | None = None,
    weights_path: PathLike | None = None,
    precision: Precision = "source-fp32",
    overwrite: bool = False,
) -> RunResult:
    """Register one 3D NIfTI pair with ``unigradicon`` or ``multigradicon`` on Metal."""
    parsed_precision = parse_precision(precision)
    with measure_stage("preprocessing"):
        prepared = _prepare_registration_inputs(
            variant,
            moving_path=moving_path,
            fixed_path=fixed_path,
            output_dir=output_dir,
            moving_modality=moving_modality,
            fixed_modality=fixed_modality,
            moving_segmentation_path=moving_segmentation_path,
            overwrite=overwrite,
        )
    _, revision, net = _open_network(
        variant, weights_path=weights_path, precision=parsed_precision
    )
    try:
        return _execute_prepared(
            net,
            variant=variant,
            precision=parsed_precision,
            revision=revision,
            prepared=prepared,
        )
    finally:
        del net
        import_mlx().clear_cache()


def load_unigradicon(
    *, weights_path: PathLike | None = None, precision: Precision = "source-fp32"
) -> RegistrationModel:
    """Load uniGradICON once for a batch of 3D registrations."""
    return RegistrationModel("unigradicon", weights_path=weights_path, precision=precision)


def load_multigradicon(
    *, weights_path: PathLike | None = None, precision: Precision = "source-fp32"
) -> RegistrationModel:
    """Load multiGradICON once for a batch of multimodal 3D registrations."""
    return RegistrationModel("multigradicon", weights_path=weights_path, precision=precision)


def run_unigradicon(
    *,
    moving_path: PathLike,
    fixed_path: PathLike,
    output_dir: PathLike,
    moving_modality: Modality,
    fixed_modality: Modality,
    moving_segmentation_path: PathLike | None = None,
    weights_path: PathLike | None = None,
    precision: Precision = "source-fp32",
    overwrite: bool = False,
) -> RunResult:
    """Register two 3D scans with uniGradICON on Metal.

    Args:
        moving_path: Finite 3D NIfTI-1 or NIfTI-2 CT or MRI (``.nii`` or ``.nii.gz``) to
            warp onto ``fixed_path``.
        fixed_path: Finite 3D NIfTI-1 or NIfTI-2 scan (``.nii`` or ``.nii.gz``) of the
            same modality as ``moving_path``.
        moving_segmentation_path: Labels from 0 to 65535 on ``moving_path``'s voxel grid,
            in the same file types; they are warped with the scan.
    """
    return run_variant(
        "unigradicon",
        moving_path=moving_path,
        fixed_path=fixed_path,
        output_dir=output_dir,
        moving_modality=moving_modality,
        fixed_modality=fixed_modality,
        moving_segmentation_path=moving_segmentation_path,
        weights_path=weights_path,
        precision=precision,
        overwrite=overwrite,
    )


def run_multigradicon(
    *,
    moving_path: PathLike,
    fixed_path: PathLike,
    output_dir: PathLike,
    moving_modality: Modality,
    fixed_modality: Modality,
    moving_segmentation_path: PathLike | None = None,
    weights_path: PathLike | None = None,
    precision: Precision = "source-fp32",
    overwrite: bool = False,
) -> RunResult:
    """Register two multimodal 3D scans (CT/MRI) with multiGradICON on Metal.

    Args:
        moving_path: Finite 3D NIfTI-1 or NIfTI-2 CT or MRI (``.nii`` or ``.nii.gz``) to
            warp onto ``fixed_path``.
        fixed_path: Finite 3D NIfTI-1 or NIfTI-2 CT or MRI (``.nii`` or ``.nii.gz``); its
            modality may differ from ``moving_path``'s.
        moving_segmentation_path: Labels from 0 to 65535 on ``moving_path``'s voxel grid,
            in the same file types; they are warped with the scan.
    """
    return run_variant(
        "multigradicon",
        moving_path=moving_path,
        fixed_path=fixed_path,
        output_dir=output_dir,
        moving_modality=moving_modality,
        fixed_modality=fixed_modality,
        moving_segmentation_path=moving_segmentation_path,
        weights_path=weights_path,
        precision=precision,
        overwrite=overwrite,
    )


def build_declaration(variant: Variant, module_name: str) -> ModelDeclaration:
    """Build the MedMLX declaration for ``unigradicon`` or ``multigradicon``."""
    if variant == "unigradicon":
        return _make_declaration(
            "unigradicon",
            module_name,
            label="uniGradICON 3D registration",
            summary="Universal 3D deformable image registration (CT or MRI) and label-map warping.",
        )
    return _make_declaration(
        "multigradicon",
        module_name,
        label="multiGradICON multimodal 3D registration",
        summary=(
            "Multimodal 3D deformable registration (CT-to-MRI, MRI-to-CT, CT, MRI) "
            "and label-map warping."
        ),
    )
