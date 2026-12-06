"""CladeFormer: Y-STR -> Y-DNA haplogroup prediction with a masked set transformer."""

from .inference.predictor import Predictor

__version__ = "0.1.0"
__all__ = ["Predictor", "__version__"]
