"""multiGradICON MedMLX entry point."""

from medmlx_core.declarations import ModelDeclaration

from unigradicon_mlx.medmlx import build_declaration, load_multigradicon, run_multigradicon

MODEL: ModelDeclaration = build_declaration("multigradicon", __name__)
run = run_multigradicon
load_model = load_multigradicon
