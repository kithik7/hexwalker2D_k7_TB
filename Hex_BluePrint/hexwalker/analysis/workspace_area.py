"""
workspace_area.py

The area a given foot can and has covered, drawn as an outline around its positions
with a small margin. Used by the GUI and by the figure scripts.
"""

import numpy as np
from scipy.spatial import ConvexHull

WORKSPACE_BLOB_MARGIN = 0.03  # BL, keeps a thin track visible as a strip


def workspace_blob_outline(points: np.ndarray, margin: float) -> np.ndarray:
    # rubber band around the points, pushed out by `margin` in every direction
    angles = np.linspace(0, 2 * np.pi, 12, endpoint=False)
    ring = margin * np.column_stack([np.cos(angles), np.sin(angles)])
    cloud = (points[:, None, :] + ring[None, :, :]).reshape(-1, 2)
    return cloud[ConvexHull(cloud).vertices]