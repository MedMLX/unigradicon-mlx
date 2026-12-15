"""uniGradICON MedMLX entry point."""

from medmlx_core.declarations import ModelDeclaration

from unigradicon_mlx.medmlx import build_declaration, load_unigradicon, run_unigradicon

MODEL: ModelDeclaration = build_declaration("unigradicon", __name__)
run = run_unigradicon
load_model = load_unigradicon
