"""fp_localizer: pose localization from sensor fingerprints via Siamese triplet learning.

Public entry points are surfaced here so callers can write
    from fp_localizer import Localizer, AnglePose
without reaching into submodules.
"""

from fp_localizer.pose_space import (
    PoseSpace, EuclideanPose, AnglePose, TWO_PI,
)
from fp_localizer.encoder import build_encoder
from fp_localizer.triplet import (
    build_triplet_model, triplet_loss,
    TripletGenerator, NeighborPositiveGenerator,
)
from fp_localizer.data import make_synthetic_map, load_map, save_map
from fp_localizer.localizer import Localizer
from fp_localizer.validation import build_held_out_set, ValidationCallback
from fp_localizer import visualization

__all__ = [
    "PoseSpace", "EuclideanPose", "AnglePose", "TWO_PI",
    "build_encoder",
    "build_triplet_model", "triplet_loss",
    "TripletGenerator", "NeighborPositiveGenerator",
    "make_synthetic_map", "load_map", "save_map",
    "Localizer",
    "build_held_out_set", "ValidationCallback",
    "visualization",
]
