"""MLX 0.32.5 tree utilities."""

from typing import overload

type Tree[T] = T | list[Tree[T]] | tuple[Tree[T], ...] | dict[str, Tree[T]]

@overload
def tree_flatten[T](tree: Tree[T], prefix: str = "") -> list[tuple[str, T]]: ...
@overload
def tree_flatten[T](
    tree: Tree[T], prefix: str = "", *, destination: dict[str, T]
) -> dict[str, T]: ...
