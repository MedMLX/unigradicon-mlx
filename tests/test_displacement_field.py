"""Round-trip registration fields without loading a network or requiring Metal."""

from pathlib import Path
from typing import cast

import nibabel as nib
import numpy as np
import pytest
from medmlx_core.volumes import NiftiHeader, save_nifti

from unigradicon_mlx.medmlx import displacement_image


@pytest.mark.parametrize("shear", [0.0, 0.3])
def test_displacement_field_preserves_fixed_grid(tmp_path: Path, shear: float) -> None:
    affine = np.diag([1.0, 1.5, 2.0, 1.0])
    affine[0, 2] = shear
    field = np.arange(72, dtype=np.float32).reshape(2, 3, 4, 3)
    path = tmp_path / "displacement.nii.gz"
    save_nifti(displacement_image(field, affine), path)

    image = nib.Nifti1Image.from_filename(path)
    header = cast(NiftiHeader, image.header)
    assert int(header["sform_code"]) == 1
    assert int(header["qform_code"]) == (1 if shear == 0 else 0)
    np.testing.assert_allclose(header.get_sform(), affine, atol=1e-6)
    assert image.shape == (4, 3, 2, 1, 3)
    actual = np.asarray(image.dataobj)[:, :, :, 0]
    np.testing.assert_array_equal(actual, field.transpose(2, 1, 0, 3))
