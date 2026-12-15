# unigradicon-mlx

Native MLX runtime for uniGradICON and multiGradICON 3D deformable registration.

## Hard rules

- Pure MLX on Metal at runtime; never import PyTorch or ITK inside `src/unigradicon_mlx`.
- Load converted SafeTensors (`unigradicon.safetensors` / `multigradicon.safetensors`) only.
- Pyright strict mode with zero warnings and zero `Any`.

## Checks

```sh
.venv/bin/python -m ruff check src tests
PYRIGHT_PYTHON_NODEJS_WHEEL=0 PYRIGHT_PYTHON_GLOBAL_NODE=1 .venv/bin/python -m pyright --pythonpath .venv/bin/python --warnings
.venv/bin/python -m pytest -q
```
