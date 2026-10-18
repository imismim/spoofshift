"""Auxiliary map targets of the CNN models, selected by the ``aux_target`` of a model config.

M2 has none, M3a a binary map and M3b a pseudo-depth map. The training notebooks call
:func:`map_fn_for` with the model config, so the three models share every line of code
except the config they load.
"""

from __future__ import annotations

from functools import partial
from pathlib import Path

from spoofshift.depth import pseudo_depth_target
from spoofshift.models.mobilenet import binary_map_target
from spoofshift.train.data import MapFn


def map_fn_for(aux_target: str | None, size: int, depth_root: Path) -> MapFn | None:
    """The target-map function of an auxiliary target.

    Args:
        aux_target: ``None``, ``"binary_map"`` or ``"pseudo_depth"``.
        size: Crop size; target maps are produced at this size.
        depth_root: Folder of the cached pseudo-depth maps (used by ``pseudo_depth``).

    Returns:
        A picklable function from a manifest row to an ``(size, size)`` map, or None.

    Raises:
        ValueError: If the target is unknown.
    """
    if aux_target is None:
        return None
    if aux_target == "binary_map":
        return partial(binary_map_target, size=size)
    if aux_target == "pseudo_depth":
        return partial(pseudo_depth_target, size=size, depth_root=Path(depth_root))
    raise ValueError(f"unknown auxiliary target: {aux_target}")
