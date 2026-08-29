"""
WASB-SBDT dataset adapter for BowlTrax bowling clips.

Drop this file into  WASB-SBDT/src/datasets/  and register it in that folder's
__init__.py (see PATCHES.md). The on-disk clip layout and CSV schema are
IDENTICAL to WASB's badminton dataset:

    <root>/<match>/frame/<clip>/00000.png ...
    <root>/<match>/csv/<clip>_ball.csv      # Frame,Visibility,X,Y

...which is exactly what BowlTrax's pipeline (bowltrax_data.py) emits, so this
is a thin alias of `Badminton` rather than a reimplementation. Subclassing (not
copying) keeps us in sync with any upstream fixes to the loader/statistics code.
"""

import logging

from omegaconf import DictConfig

# Reuse Badminton's loader wholesale -- same single-ball, per-clip-CSV format.
from .badminton import Badminton, load_csv, get_video_clips  # noqa: F401

log = logging.getLogger(__name__)


class Bowling(Badminton):
    """
    Bowling ball detection clips. Schema is identical to Badminton
    (Frame, Visibility, X, Y ball centres over consecutive frames), so no method
    overrides are needed -- everything is driven by the `bowling.yaml` config.
    """

    def __init__(self, cfg: DictConfig) -> None:
        super().__init__(cfg)
        log.info("=> Bowling dataset ready (WASB badminton-format clips)")


# Module-level clip getter under a bowling-specific name, matching the naming
# convention WASB uses in datasets/__init__.py (get_<sport>_clips).
get_bowling_clips = get_video_clips
