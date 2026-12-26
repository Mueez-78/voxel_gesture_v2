"""Coordinate mathematics shared by gestures, voxels and rendering.

Conventions (identical to Ursina/Panda3D as configured by Ursina, verified
empirically by ``tests/test_ursina_conventions.py`` when Ursina is present):

* Camera space == world space: camera at the origin, +x right, +y up, +z forward.
* Image space: ``u`` in [0, 1] left->right, ``v`` in [0, 1] top->bottom
  (MediaPipe's normalised landmark convention, after the optional mirror flip).
* Rotation of the voxel scene is ``R = Ry(yaw) @ Rx(pitch)`` (right-handed),
  which matches what Ursina does for ``entity.rotation = (pitch, yaw, 0)``.

Why a ray instead of "multiplier" constants
-------------------------------------------
A pixel (u, v) corresponds to a *ray* through the camera centre.  Every point
on that ray projects back to the same pixel, so placing the 3D cursor at *any*
depth ``d`` along the ray keeps it exactly under the fingertip on screen.  The
original prototype computed the visible plane size for depth 20 but placed the
cursor at depth 15, which produced a 20/15 = 1.33x error.  :func:`unproject`
is the exact inverse of :func:`project`; a unit test checks the round trip.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Tuple

import numpy as np

Vec = np.ndarray


def tan_half_fov(h_fov_deg: float, v_fov_deg: float) -> Tuple[float, float]:
    """Return (tan(hfov/2), tan(vfov/2)).

    Taking *both* angles from the real lens avoids guessing whether a given
    engine's ``fov`` property is horizontal or vertical (in Ursina 8 it is
    horizontal - the prototype assumed vertical).
    """
    return math.tan(math.radians(h_fov_deg) / 2.0), math.tan(math.radians(v_fov_deg) / 2.0)


def unproject(u: float, v: float, depth: float, tan_h: float, tan_v: float) -> Vec:
    """Image point (u, v) at forward distance ``depth`` -> camera-space point."""
    return np.array([(2.0 * u - 1.0) * depth * tan_h,
                     (1.0 - 2.0 * v) * depth * tan_v,
                     depth], dtype=float)


def project(p: Vec, tan_h: float, tan_v: float) -> Tuple[float, float]:
    """Camera-space point -> image point (u, v). Inverse of :func:`unproject`."""
    z = float(p[2])
    if z <= 1e-9:
        raise ValueError("point is behind the camera")
    return (0.5 * (1.0 + float(p[0]) / (z * tan_h)),
            0.5 * (1.0 - float(p[1]) / (z * tan_v)))


def rot_x(deg: float) -> Vec:
    c, s = math.cos(math.radians(deg)), math.sin(math.radians(deg))
    return np.array([[1, 0, 0], [0, c, -s], [0, s, c]], dtype=float)


def rot_y(deg: float) -> Vec:
    c, s = math.cos(math.radians(deg)), math.sin(math.radians(deg))
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]], dtype=float)


def scene_rotation(yaw_deg: float, pitch_deg: float) -> Vec:
    return rot_y(yaw_deg) @ rot_x(pitch_deg)


def depth_from_scale(scale: float, ref_scale: float, pivot_depth: float,
                     gain: float = 1.0, half_range: float = 6.0) -> float:
    """Offset (world units, +ve = away from camera) of the cursor from the pivot plane.

    Apparent size of a hand is inversely proportional to its distance from a
    pinhole camera: ``scale ~ 1 / D``.  Writing ``D / D_ref = ref_scale / scale``
    gives the *relative* hand distance, which is independent of the unknown
    absolute hand size and camera focal length.  A hand moving to 0.8x of its
    reference distance (toward the camera) moves the cursor 20 % of
    ``pivot_depth`` toward the camera when ``gain`` is 1.  The result is
    clamped to the usable range so a noisy size estimate cannot fling the
    cursor out of the workspace.
    """
    if scale <= 1e-6 or ref_scale <= 1e-6:
        return 0.0
    rel = ref_scale / scale          # D / D_ref
    offset = (rel - 1.0) * pivot_depth * gain
    return float(max(-half_range, min(half_range, offset)))


@dataclass
class SceneTransform:
    """Pose of the voxel scene: yaw/pitch rotation, zoom, pan, at ``pivot``.

    Local coordinates are measured in *cells* (1.0 == one voxel edge) with the
    grid centre at the local origin.  ``world = pivot + pan + R @ (local * s)``
    where ``s = zoom * voxel_size``.
    """
    yaw: float = 0.0
    pitch: float = 0.0
    zoom: float = 1.0
    pan: Vec = field(default_factory=lambda: np.zeros(3))
    center_offset: Vec = field(default_factory=lambda: np.zeros(3))   # puts the pivot at the workspace centre
    pivot_depth: float = 14.0
    voxel_size: float = 0.4

    @property
    def scale(self) -> float:
        return self.zoom * self.voxel_size

    @property
    def pivot(self) -> Vec:
        return np.array([0.0, 0.0, self.pivot_depth]) + self.center_offset + self.pan

    def rotation(self) -> Vec:
        return scene_rotation(self.yaw, self.pitch)

    def local_to_world(self, cell_pos) -> Vec:
        return self.pivot + self.rotation() @ (np.asarray(cell_pos, dtype=float) * self.scale)

    def world_to_local(self, world_pos) -> Vec:
        """World point -> continuous cell coordinates (not yet snapped)."""
        return self.rotation().T @ (np.asarray(world_pos, dtype=float) - self.pivot) / self.scale


class DepthFilter:
    """Dead band + low-pass for the hand-size depth estimate.

    Apparent palm size is a noisy proxy for distance: a few percent of jitter is normal and, scaled by
    the pivot depth, becomes one or two cells of z movement, which thickens every stroke.  The dead band
    (a "backlash" filter) ignores any change smaller than ``deadband`` around the held value and, once
    exceeded, follows the input at a distance of ``deadband`` so there is no step.  The low-pass then
    smooths the transition so the cursor never jumps when the hand moves in depth.
    """

    def __init__(self, deadband: float = 0.0, smoothing_hz: float = 0.0):
        self.deadband = float(deadband)
        self.smoothing_hz = float(smoothing_hz)
        self.held: float | None = None       # output of the dead band
        self.value = 0.0                     # low-passed output
        self._t: float | None = None

    def reset(self) -> None:
        self.held = None
        self.value = 0.0
        self._t = None

    def update(self, x: float, now: float) -> float:
        if self.held is None:
            self.held = self.value = float(x)
        else:
            d = x - self.held
            if d > self.deadband:
                self.held = x - self.deadband
            elif d < -self.deadband:
                self.held = x + self.deadband
        dt = 0.0 if self._t is None else max(0.0, now - self._t)
        self._t = now
        if self.smoothing_hz <= 0 or dt <= 0:
            self.value = self.held if self.smoothing_hz <= 0 else self.value
        else:
            a = 1.0 - math.exp(-self.smoothing_hz * dt)
            self.value += a * (self.held - self.value)
        return self.value
