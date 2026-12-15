"""Repository-used MLX 0.32.5 neural-network APIs."""

from collections.abc import Iterator, Sequence
from typing import Self

from mlx.core import array
from mlx.utils import Tree

type Parameters = dict[str, Tree[array]]
type Shape = int | Sequence[int]

class Module:
    def __init__(self) -> None: ...
    def __iter__(self) -> Iterator[str]: ...
    def parameters(self) -> Parameters: ...
    def load_weights(
        self, file_or_weights: str | list[tuple[str, array]], strict: bool = True
    ) -> Self: ...
    def eval(self) -> Self: ...

class Conv3d(Module):
    weight: array
    bias: array
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: Shape,
        stride: Shape = 1,
        padding: Shape = 0,
        dilation: Shape = 1,
        bias: bool = True,
    ) -> None: ...
    def __call__(self, x: array) -> array: ...

class ConvTranspose3d(Module):
    weight: array
    bias: array
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: Shape,
        stride: Shape = 1,
        padding: Shape = 0,
        dilation: Shape = 1,
        output_padding: Shape = 0,
        bias: bool = True,
    ) -> None: ...
    def __call__(self, x: array) -> array: ...

class BatchNorm(Module):
    weight: array
    bias: array
    running_mean: array
    running_var: array
    eps: float
    def __init__(
        self,
        num_features: int,
        eps: float = 1e-5,
        momentum: float = 0.1,
        affine: bool = True,
        track_running_stats: bool = True,
    ) -> None: ...
    def __call__(self, x: array) -> array: ...

def leaky_relu(x: array, negative_slope: float = 0.01) -> array: ...
