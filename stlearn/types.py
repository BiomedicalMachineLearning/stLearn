from typing import Literal

import matplotlib.colors

_SIMILARITY_MATRIX = Literal["cosine", "euclidean", "pearson", "spearman"]
_METHOD = Literal["mean", "median", "sum"]
_QUALITY = Literal["fulres", "hires", "lowres"]
_BACKGROUND = Literal["black", "white"]

# The tissue image to draw behind a plot: "auto" chooses one, None draws none,
# and any other string is the name of an image, which must exist.
type ImageChoice = Literal["auto"] | str | None

# The colour map for a plot: the name of one (a matplotlib colormap or an stLearn
# palette such as "default"), or a matplotlib LinearSegmentedColormap.
type CmapChoice = str | matplotlib.colors.LinearSegmentedColormap

__all__ = [
    "_BACKGROUND",
    "_METHOD",
    "_QUALITY",
    "_SIMILARITY_MATRIX",
    "CmapChoice",
    "ImageChoice",
]
