"""Perspective camera, textured membrane rendering, and plane rectification.

World X and Y follow the ideal image axes. Positive world Z points from the
undeformed speckle plane toward the camera. Distances and displacement are in mm.
"""

from dataclasses import dataclass, replace
from functools import cached_property
from math import cos, isfinite, pi, radians, sin, tan

import cv2
import numpy as np


@dataclass(frozen=True)
class CameraConfig:
    """Camera center in mm, view orientation and FOV in degrees, and lens coefficients."""

    shift_x: float = 3.0
    shift_y: float = -2.0
    distance: float = 30.0
    tilt_x: float = 8.0
    tilt_y: float = -12.0
    roll: float = 5.0
    k1: float = -0.12
    k2: float = 0.025
    fov_x: float = 60.0

    def __post_init__(self):
        if not all(isfinite(value) for value in vars(self).values()):
            raise ValueError("Camera parameters must be finite.")
        if self.distance <= 0 or not 0 < self.fov_x < 180:
            raise ValueError("Camera distance must be positive and horizontal FOV must be in (0, 180).")
        if self.k1 < -1 / 3 or self.k2 < -0.03:
            raise ValueError("Monotone fisheye projection requires k1 >= -1/3 and k2 >= -0.03.")


class Camera:
    def __init__(self, config: CameraConfig, width: int, height: int):
        if width < 2 or height < 2:
            raise ValueError("Image dimensions must both be at least two pixels.")
        self.config = config
        self.width = width
        self.height = height
        self.focal_px = width / (2 * tan(radians(config.fov_x) / 2))
        self.center_x = (width - 1) / 2
        self.center_y = (height - 1) / 2
        ax, ay, az = map(radians, (config.tilt_x, config.tilt_y, config.roll))
        rx = ((1, 0, 0), (0, cos(ax), -sin(ax)), (0, sin(ax), cos(ax)))
        ry = ((cos(ay), 0, sin(ay)), (0, 1, 0), (-sin(ay), 0, cos(ay)))
        rz = ((cos(az), -sin(az), 0), (sin(az), cos(az), 0), (0, 0, 1))
        rotation = np.asarray(rz) @ np.asarray(ry) @ np.asarray(rx)
        self.rotation = rotation.astype(np.float32)

    def _distorted_radius(self, theta, slope):
        # theta is the ray angle and slope = tan(theta).
        # k1 = 0, k2 = 0 is pinhole. k1 = -1/3, k2 = 0 is equidistant fisheye.
        k1 = self.config.k1
        return (1 + 3 * k1) * slope - 3 * k1 * theta + self.config.k2 * theta**5

    def _inverse_radius(self, radius):
        """Recover the perspective ray slope from the distorted radial pixel coordinate."""
        if self.config.k1 == 0 and self.config.k2 == 0:
            return radius, np.isfinite(radius)
        k1, k2 = self.config.k1, self.config.k2
        limit = pi / 2 - 1e-5
        valid = np.isfinite(radius) & (radius <= self._distorted_radius(limit, tan(limit)))
        observed = np.where(valid, radius, 0)
        lower = np.zeros_like(observed)
        upper = np.full_like(observed, limit)
        theta = np.arctan(observed)
        for _ in range(16):
            slope = np.tan(theta)
            error = self._distorted_radius(theta, slope) - observed
            done = np.abs(error) <= 1e-7 * (1 + observed)
            if done.all():
                break
            lower = np.where(error < 0, theta, lower)
            upper = np.where(error > 0, theta, upper)
            derivative = (1 + 3 * k1) * (1 + slope * slope) - 3 * k1 + 5 * k2 * theta**4
            candidate = theta - error / derivative
            in_bracket = (candidate > lower) & (candidate < upper)
            theta = np.where(done, theta, np.where(in_bracket, candidate, (lower + upper) / 2))
        return np.tan(theta), valid

    def project(self, x, y, z=0):
        """Project material positions in world coordinates to (pixel x, pixel y)."""
        x, y, z = np.broadcast_arrays(*(np.asarray(a, dtype=np.float32) for a in (x, y, z)))
        world_x = x - self.config.shift_x
        world_y = y - self.config.shift_y
        world_depth = self.config.distance - z
        r = self.rotation
        horizontal = r[0, 0] * world_x + r[0, 1] * world_y + r[0, 2] * world_depth
        vertical = r[1, 0] * world_x + r[1, 1] * world_y + r[1, 2] * world_depth
        depth = r[2, 0] * world_x + r[2, 1] * world_y + r[2, 2] * world_depth
        valid = np.isfinite(depth) & (depth > 1e-6)
        u = np.divide(horizontal, depth, out=np.zeros_like(depth), where=valid)
        v = np.divide(vertical, depth, out=np.zeros_like(depth), where=valid)
        if self.config.k1 != 0 or self.config.k2 != 0:
            slope = np.hypot(u, v)
            radius = self._distorted_radius(np.arctan(slope), slope)
            scale = np.divide(radius, slope, out=np.ones_like(slope), where=slope > 0)
            u *= scale
            v *= scale
        return (
            np.where(valid, self.focal_px * u + self.center_x, np.nan),
            np.where(valid, self.focal_px * v + self.center_y, np.nan),
        )

    def _plane_rays(self, pixel_x, pixel_y):
        u = (np.asarray(pixel_x, dtype=np.float32) - self.center_x) / self.focal_px
        v = (np.asarray(pixel_y, dtype=np.float32) - self.center_y) / self.focal_px
        radius = np.hypot(u, v)
        slope, valid = self._inverse_radius(radius)
        scale = np.divide(slope, radius, out=np.ones_like(radius), where=radius > 0)
        u, v = u * scale, v * scale
        r = self.rotation
        ray_x = r[0, 0] * u + r[1, 0] * v + r[2, 0]
        ray_y = r[0, 1] * u + r[1, 1] * v + r[2, 1]
        ray_depth = r[0, 2] * u + r[1, 2] * v + r[2, 2]
        valid &= np.isfinite(ray_depth) & (ray_depth > 1e-6)
        slope_x = np.divide(ray_x, ray_depth, out=np.zeros_like(ray_x), where=valid)
        slope_y = np.divide(ray_y, ray_depth, out=np.zeros_like(ray_y), where=valid)
        x = self.config.shift_x + self.config.distance * slope_x
        y = self.config.shift_y + self.config.distance * slope_y
        return x, y, slope_x, slope_y, valid

    @cached_property
    def _grid_rays(self):
        pixel_y, pixel_x = np.indices((self.height, self.width), dtype=np.float32)
        return self._plane_rays(pixel_x, pixel_y)

    def pixel_to_plane(self, pixel_x, pixel_y):
        """Return the world X and Y of the ray at Z = 0."""
        x, y, _, _, valid = self._plane_rays(pixel_x, pixel_y)
        return np.where(valid, x, np.nan), np.where(valid, y, np.nan)

    def forward_rectified(self, x, y, z, baseline, *, lens, tilt, position):
        """Project world points through the same plane-based mapping as rectification()."""
        target = _rectified_camera(self, baseline, lens=lens, tilt=tilt, position=position)
        if not position:
            return target.project(x, y, z)
        x, y, z = np.broadcast_arrays(*(np.asarray(a, dtype=np.float32) for a in (x, y, z)))
        depth = self.config.distance - z
        scale = np.divide(
            self.config.distance,
            depth,
            out=np.full_like(depth, np.nan),
            where=depth > 1e-6,
        )
        plane_x = self.config.shift_x + (x - self.config.shift_x) * scale
        plane_y = self.config.shift_y + (y - self.config.shift_y) * scale
        return target.project(plane_x, plane_y, 0)


def _rectified_camera(camera, baseline, *, lens, tilt, position):
    raw = camera.config
    ideal = baseline.config
    config = replace(
        raw,
        k1=ideal.k1 if lens else raw.k1,
        k2=ideal.k2 if lens else raw.k2,
        fov_x=ideal.fov_x if lens else raw.fov_x,
        tilt_x=ideal.tilt_x if tilt else raw.tilt_x,
        tilt_y=ideal.tilt_y if tilt else raw.tilt_y,
        roll=ideal.roll if tilt else raw.roll,
        shift_x=ideal.shift_x if position else raw.shift_x,
        shift_y=ideal.shift_y if position else raw.shift_y,
        distance=ideal.distance if position else raw.distance,
    )
    if config == ideal:
        return baseline
    if config == raw and (camera.width, camera.height) == (baseline.width, baseline.height):
        return camera
    return Camera(config, baseline.width, baseline.height)


def rectification(camera, baseline, *, lens: bool, tilt: bool, position: bool):
    """Build a cv2.remap destination-to-source map using the undeformed plane."""
    target = _rectified_camera(camera, baseline, lens=lens, tilt=tilt, position=position)
    x, y, _, _, valid = target._grid_rays
    raw_x, raw_y = camera.project(x, y)
    valid = valid & np.isfinite(raw_x) & np.isfinite(raw_y)
    return np.where(valid, raw_x, -1), np.where(valid, raw_y, -1)


def render(camera, texture, deformation, texture_width_mm, texture_height_mm):
    """Render the material texture through the camera, returning a frame and validity mask.

    deformation(x, y) returns (dx, dy, z) at material coordinates. Use None for
    the undeformed plane. The texture footprint is centered on the world origin.
    """
    if texture.ndim != 2 or texture.dtype != np.uint8 or not texture.size:
        raise ValueError("Texture must be a nonempty one-channel uint8 array.")
    if not (
        isfinite(texture_width_mm) and isfinite(texture_height_mm)
        and texture_width_mm > 0 and texture_height_mm > 0
    ):
        raise ValueError("Both texture dimensions must be positive and finite.")

    x, y, slope_x, slope_y, valid = camera._grid_rays
    if deformation is not None:
        x, y, converged = _intersect_surface(
            x, y, slope_x, slope_y, valid, deformation, camera.config.distance,
        )
        valid = valid & converged

    height, width = texture.shape
    map_x = x * (width / texture_width_mm) + (width - 1) / 2
    map_y = y * (height / texture_height_mm) + (height - 1) / 2
    valid = (
        valid
        & (map_x >= -0.5) & (map_x <= width - 0.5)
        & (map_y >= -0.5) & (map_y <= height - 0.5)
    )
    map_x = np.where(valid, map_x, 0).astype(np.float32, copy=False)
    map_y = np.where(valid, map_y, 0).astype(np.float32, copy=False)
    frame = cv2.remap(texture, map_x, map_y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    frame[~valid] = 0
    return frame, valid


def _intersect_surface(plane_x, plane_y, slope_x, slope_y, valid, deformation, distance):
    # A point on the ray has world XY = plane XY - slope * z. At an
    # intersection this also equals material XY + the in-plane deformation.
    x, y = plane_x, plane_y
    tolerance_mm = 0.0001
    for _ in range(16):
        dx, dy, z = deformation(x, y)
        next_x = plane_x - slope_x * z - dx
        next_y = plane_y - slope_y * z - dy
        converged = (np.abs(next_x - x) <= tolerance_mm) & (np.abs(next_y - y) <= tolerance_mm)
        if np.all(converged | ~valid):
            return x, y, converged & (z < distance - 1e-6)
        x = np.where(converged | ~valid, x, next_x)
        y = np.where(converged | ~valid, y, next_y)

    # Refine steep regions that are not a contraction under fixed-point updates.
    retry = valid & ~converged
    visible = np.broadcast_to(z < distance - 1e-6, x.shape).copy()
    x_resolved, y_resolved = _refine_intersection(
        x[retry], y[retry], plane_x[retry], plane_y[retry], slope_x[retry], slope_y[retry],
        deformation, tolerance_mm,
    )
    x[retry], y[retry] = x_resolved, y_resolved
    dx, dy, z = deformation(x_resolved, y_resolved)
    visible[retry] = z < distance - 1e-6
    converged[retry] = (
        (np.abs(x_resolved + dx + slope_x[retry] * z - plane_x[retry]) <= tolerance_mm)
        & (np.abs(y_resolved + dy + slope_y[retry] * z - plane_y[retry]) <= tolerance_mm)
    )
    return x, y, converged & visible


def _refine_intersection(x, y, plane_x, plane_y, slope_x, slope_y, deformation, tolerance):
    step_mm = 0.002
    for _ in range(10):
        dx, dy, z = deformation(x, y)
        residual_x = x + dx + slope_x * z - plane_x
        residual_y = y + dy + slope_y * z - plane_y
        active = (np.abs(residual_x) > tolerance) | (np.abs(residual_y) > tolerance)
        if not active.any():
            break
        dx_x, dy_x, z_x = deformation(x + step_mm, y)
        dx_y, dy_y, z_y = deformation(x, y + step_mm)
        j_xx = 1 + (dx_x - dx + slope_x * (z_x - z)) / step_mm
        j_xy = (dx_y - dx + slope_x * (z_y - z)) / step_mm
        j_yx = (dy_x - dy + slope_y * (z_x - z)) / step_mm
        j_yy = 1 + (dy_y - dy + slope_y * (z_y - z)) / step_mm
        determinant = j_xx * j_yy - j_xy * j_yx
        active &= np.abs(determinant) > 1e-6
        step_x = np.divide(
            j_yy * residual_x - j_xy * residual_y, determinant, out=np.zeros_like(x), where=active,
        )
        step_y = np.divide(
            j_xx * residual_y - j_yx * residual_x, determinant, out=np.zeros_like(y), where=active,
        )
        scale = 2 / np.maximum(2, np.hypot(step_x, step_y))
        x -= scale * step_x
        y -= scale * step_y
    return x, y
