"""Preview images of a reconstructed volume: the sample cylinder in slices, and one shaded 3D cut-away (NumPy only)."""

from typing import Any

import numpy as np
from numpy.typing import NDArray

__all__ = ["outside_cylinder", "render_cutaway"]


def outside_cylinder(image: NDArray[Any], radius: float, plane: str) -> NDArray[np.float32]:
    """Copy of a slice with NaN outside the reconstructed cylinder (a circle in xy, a band of columns in xz/yz).

    Args:
        image: float (y, x) for plane "xy", or (z, x) / (z, y) for "xz" / "yz".
        radius: Cylinder radius in pixels, around the centre of the slice width.
        plane: "xy", "xz" or "yz".

    Returns:
        float32, same shape.
    """
    out = np.array(image, np.float32)
    columns = np.abs(np.arange(out.shape[1]) - (out.shape[1] - 1) / 2) > radius
    if plane == "xy":
        rows = np.arange(out.shape[0])[:, None] - (out.shape[0] - 1) / 2
        out[np.hypot(rows, np.arange(out.shape[1]) - (out.shape[1] - 1) / 2) > radius] = np.nan
    else:
        out[:, columns] = np.nan
    return out


def render_cutaway(
    volume: NDArray[Any],
    radius: float,
    contrast: tuple[float, float],
    elevation: float = 25.0,
    azimuth: float = -60.0,
    size: int = 1000,
    step: float = 0.7,
    cut_deg: float = 90.0,
) -> NDArray[np.uint8]:
    """Shaded 3D view of the sample cylinder with a wedge of its upper half cut away (orthographic ray casting).

    Each screen pixel shows the grey value of the first voxel of the cylinder (minus the wedge) its ray meets, shaded
    by the surface direction. Made for small (binned) volumes: cost grows with size² · volume height.

    Args:
        volume: (z, y, x) float volume (e.g. binned 4x for display).
        radius: Cylinder radius in voxels of `volume`.
        contrast: Grey values shown black and white.
        elevation, azimuth: View direction in degrees.
        size: Output edge length in pixels.
        step: Ray step in voxels.
        cut_deg: Opening angle of the wedge, facing the viewer.

    Returns:
        uint8 (size, size, 3) RGB image, white background. One pixel is (2 * (hypot(radius, nz / 2) + 2)) / size
        voxels of `volume`.
    """
    nz, ny, nx = volume.shape
    cy, cx, cz = (ny - 1) / 2, (nx - 1) / 2, (nz - 1) / 2
    el, az = np.deg2rad(elevation), np.deg2rad(azimuth)
    eye = np.array([np.cos(el) * np.cos(az), np.cos(el) * np.sin(az), np.sin(el)])
    right = np.array([-np.sin(az), np.cos(az), 0.0])
    up = np.cross(eye, right)
    half = np.hypot(radius, nz / 2) + 2
    screen = np.linspace(-half, half, size)
    depth = np.arange(0, 2 * half, step)
    cut_cos = np.cos(np.deg2rad(cut_deg / 2))
    light = eye + 0.6 * up - 0.4 * right
    light /= np.linalg.norm(light)
    edges = (az - np.deg2rad(cut_deg / 2), az + np.deg2rad(cut_deg / 2))
    walls = (np.array([-np.sin(edges[0]), np.cos(edges[0]), 0.0]), np.array([np.sin(edges[1]), -np.cos(edges[1]), 0.0]))
    low, high = contrast
    image = np.ones((size, size), np.float64)
    for row in range(0, size, 16):
        t = screen[::-1][row : row + 16]
        origin = t[:, None, None] * up + screen[None, :, None] * right + half * eye
        points = origin[:, :, None, :] - depth[None, None, :, None] * eye
        x, y, z = points[..., 0], points[..., 1], points[..., 2]
        r = np.hypot(x, y)
        in_cut = (x * np.cos(az) + y * np.sin(az) >= r * cut_cos) & (z > 0)
        solid = (r <= radius) & (np.abs(z) <= cz) & ~in_cut
        hit = solid.any(axis=2)
        first = solid.argmax(axis=2)
        rows_i, cols_i = np.nonzero(hit)
        k = first[rows_i, cols_i]
        px, py, pz = (points[rows_i, cols_i, k, i] for i in range(3))
        qx, qy, qz = (points[rows_i, cols_i, np.maximum(k - 1, 0), i] for i in range(3))  # just before the surface
        normals = np.zeros((len(k), 3))
        lateral = np.hypot(qx, qy) > radius
        top = ~lateral & (qz > cz)
        bottom = ~lateral & (qz < -cz)
        cut = ~(lateral | top | bottom)
        floor = cut & (pz <= step * 1.5)
        normals[lateral, :2] = np.stack([px, py], axis=1)[lateral] / radius
        normals[top | floor, 2] = 1.0
        normals[bottom, 2] = -1.0
        wall = cut & ~floor
        angle = np.arctan2(py, px)
        to_first = np.abs(np.angle(np.exp(1j * (angle - edges[0]))))
        nearer_first = to_first < np.abs(np.angle(np.exp(1j * (angle - edges[1]))))
        normals[wall & nearer_first] = walls[0]
        normals[wall & ~nearer_first] = walls[1]
        zi = np.clip(np.round(cz - pz).astype(int), 0, nz - 1)
        yi = np.clip(np.round(py + cy).astype(int), 0, ny - 1)
        xi = np.clip(np.round(px + cx).astype(int), 0, nx - 1)
        grey = np.clip((volume[zi, yi, xi] - low) / (high - low), 0, 1)
        image[row + rows_i, cols_i] = grey * (0.55 + 0.45 * np.clip(normals @ light, 0, 1))
    grey8 = np.round(np.nan_to_num(image, nan=1.0) * 255).astype(np.uint8)
    return np.repeat(grey8[:, :, None], 3, axis=2)
