# SPDX-License-Identifier: LGPL-3.0-or-later
# Copyright (C) 2026 Shibaji Chakraborty
"""Rays, media and exact losses for the absorption tests. Nothing here uses `skymamba.absorption` or `skymamba.physics`."""

from dataclasses import dataclass, replace

import numpy as np
from scipy import constants
from scipy.integrate import solve_ivp

from skymamba.contracts import Mode, RayPath, RayStatus
from skymamba.ionosphere.analytic import LayeredMedium

from .closed_forms import refractive_index_squared

C_KM_S, RE_KM = 299792.458, 6371.0
DB = 20.0 / np.log(10.0)
FP2 = constants.e**2 / (4 * np.pi**2 * constants.epsilon_0 * constants.m_e)


def density(fp_hz):
    return fp_hz**2 / FP2


def gyro_hz(b_t):
    return constants.e * b_t / (2 * np.pi * constants.m_e)


def db_per_km(freq_hz, im_n):
    return DB * 2 * np.pi * freq_hz / C_KM_S * abs(im_n)


def index(freq_hz, ne, nu, b=0.0, theta_deg=0.0, mode="isotropic"):
    """Complex index from the dielectric tensor, for X < 1 - Y: O is then the wave with the larger real part."""
    x, y, z = FP2 * ne / freq_hz**2, gyro_hz(b) / freq_hz, nu / (2 * np.pi * freq_hz)
    if mode == "isotropic":
        return np.conj(np.sqrt(np.conj(1 - x / (1 - 1j * z))))
    pair = sorted(refractive_index_squared(x, y, theta_deg, z), key=lambda v: v.real)
    return np.sqrt(pair[1] if mode == "O" else pair[0])


@dataclass(frozen=True)
class LinearLayer(LayeredMedium):
    base_km: float = 100.0
    slope_m3_km: float = 1e10

    def profile(self, alt_km):
        up = alt_km > self.base_km
        return np.where(up, self.slope_m3_km * (alt_km - self.base_km), 0.0), np.where(up, self.slope_m3_km, 0.0)


@dataclass(frozen=True)
class DRegion(LayeredMedium):
    """Density and collision frequency that change exponentially with height, from ``bottom_km`` to the top."""

    n0_m3: float = 1.0
    beta_km: float = 0.15
    nu0_hz: float = 1.8e11
    nu_scale_km: float = 1 / 0.15
    bottom_km: float = 0.0

    def profile(self, alt_km):
        ne = np.where(alt_km >= self.bottom_km, self.n0_m3 * np.exp(self.beta_km * alt_km), 0.0)
        return ne, self.beta_km * ne

    def state(self, lat_deg, lon_deg, alt_km, time_s=0.0):
        s = super().state(lat_deg, lon_deg, alt_km, time_s)
        alt = np.broadcast_to(alt_km, s.ne_m3.shape)
        return replace(s, nu_hz=self.nu0_hz * np.exp(-alt / self.nu_scale_km))


def basis(lat_deg, lon_deg):
    la, lo = np.radians(lat_deg), np.radians(lon_deg)
    up = np.array([np.cos(la) * np.cos(lo), np.cos(la) * np.sin(lo), np.sin(la)])
    east = np.array([-np.sin(lo), np.cos(lo), 0.0])
    return np.array([east, np.cross(up, east), up])


def places(xyz):
    """Latitude, longitude, height of points (n, 3)."""
    r = np.linalg.norm(xyz, axis=1)
    return np.degrees(np.arcsin(xyz[:, 2] / r)), np.degrees(np.arctan2(xyz[:, 1], xyz[:, 0])), r - RE_KM


def ray_from(freq_hz, xyz, p, group, phase, length, status=RayStatus.GROUND, **meta):
    lat, lon, alt = places(xyz)
    size = np.linalg.norm(p, axis=1)
    d = np.array([basis(a, o) @ v for a, o, v in zip(lat, lon, p / np.where(size > 0, size, 1)[:, None], strict=True)])
    return RayPath(freq_hz, Mode.ISOTROPIC, status, lat, lon, alt, d, length, group, phase, meta)


def straight_ray(freq_hz, points_km, elevation_deg, azimuth_deg=0.0, n=1.0, lat_deg=0.0, lon_deg=0.0):
    """A straight line from the ground in a uniform plasma of index n, with points at the lengths given."""
    s, e, a = np.asarray(points_km, dtype=float), np.radians(elevation_deg), np.radians(azimuth_deg)
    b = basis(lat_deg, lon_deg)
    u = np.array([np.cos(e) * np.sin(a), np.cos(e) * np.cos(a), np.sin(e)]) @ b
    return ray_from(freq_hz, RE_KM * b[2] + s[:, None] * u, np.tile(u, (s.size, 1)), s / n, s * n, s)


def trace(medium, freq_hz, elevation_deg, step_km=5.0, lat_deg=30.0, azimuth_deg=40.0):
    """An isotropic ray on the sphere to its landing, integrated to rounding, with points every ``step_km`` of group path."""

    def rhs(_, y):
        r = np.linalg.norm(y[:3])
        s = medium.state(0.0, 0.0, r - RE_KM)
        x, dx = FP2 * float(s.ne_m3) / freq_hz**2, FP2 * float(s.grad_ne_m3_km[2]) / freq_hz**2
        return np.concatenate([y[3:6], -0.5 * dx * y[:3] / r, [1.0 - x, np.linalg.norm(y[3:6])]])

    def ground(_, y):
        return np.linalg.norm(y[:3]) - RE_KM

    ground.terminal, ground.direction = True, -1
    e, a, b = np.radians(elevation_deg), np.radians(azimuth_deg), basis(lat_deg, 0.0)
    p0 = np.array([np.cos(e) * np.sin(a), np.cos(e) * np.cos(a), np.sin(e)]) @ b
    y0 = np.concatenate([RE_KM * b[2], p0, [0.0, 0.0]])
    out = solve_ivp(rhs, (0, 5000), y0, method="DOP853", rtol=1e-12, atol=1e-10, events=ground, dense_output=True, max_step=5.0)
    end = out.t_events[0][0]
    t = np.append(np.arange(0.0, end - 1e-6, step_km), end)
    y = out.sol(t).T
    return ray_from(freq_hz, y[:, :3], y[:, 3:6], t, y[:, 6], y[:, 7])


def every(ray, k):
    """The ray with only every k-th point, and its last one."""
    i = np.unique(np.append(np.arange(0, ray.alt_km.size, k), ray.alt_km.size - 1))
    names = ("lat_deg", "lon_deg", "alt_km", "direction", "ray_length_km", "group_path_km", "phase_path_km")
    return replace(ray, **{n: getattr(ray, n)[i] for n in names})


# ---------------------------------------------------------------- full waves


@dataclass(frozen=True)
class Layer(LayeredMedium):
    """Chapman layer (c = 1/2) with X = 1/share at its peak for ``freq_hz``, and nu = z omega."""

    freq_hz: float = 3e6
    share: float = 0.5
    scale_km: float = 2.0
    z: float = 1e-3
    peak_km: float = 120.0

    def x(self, alt_km):
        u = (np.asarray(alt_km, dtype=float) - self.peak_km) / self.scale_km
        return np.exp(0.5 * (1 - u - np.exp(-np.maximum(u, -50.0)))) / self.share

    def profile(self, alt_km):
        ne, u = density(self.freq_hz) * self.x(alt_km), (alt_km - self.peak_km) / self.scale_km
        return ne, ne * 0.5 * (np.exp(-np.maximum(u, -50.0)) - 1) / self.scale_km

    def state(self, lat_deg, lon_deg, alt_km, time_s=0.0):
        s = super().state(lat_deg, lon_deg, alt_km, time_s)
        return replace(s, nu_hz=np.full(s.ne_m3.shape, self.z * 2 * np.pi * self.freq_hz))

    @property
    def base_km(self):
        return self.peak_km - 5.2 * self.scale_km


def field_at_dip(dip_deg, b_t=5e-5):
    return (0.0, b_t * np.cos(np.radians(dip_deg)), -b_t * np.sin(np.radians(dip_deg)))


def echo_loss_db(n2, freq_hz, bottom_km, top_km):
    """Loss of the echo from the wave equation E'' + k^2 n^2 E = 0, from an evanescent wave at the top to empty space at the bottom.

    R = down/up of E obeys R' = i k/2 (4 R + (1 + R)^2 (n^2 - 1)).
    """
    k = 2 * np.pi * freq_hz / C_KM_S
    n = np.conj(np.sqrt(np.conj(complex(n2(top_km)))))
    out = solve_ivp(
        lambda h, r: 0.5j * k * (4 * r + (1 + r) ** 2 * (n2(h) - 1)),
        (top_km, bottom_km),
        np.array([(1 - n) / (1 + n)], dtype=complex),
        method="DOP853",
        rtol=1e-10,
        atol=1e-13,
    )
    return -20 * np.log10(abs(out.y[0, -1]))


def _transverse(x, y, z, dip_deg):
    """The 2 x 2 matrix M of E'' + k^2 M E = 0 at vertical incidence, after the vertical field is eliminated."""
    d = np.radians(dip_deg)
    b = np.array([0.0, np.cos(d), -np.sin(d)])
    cross = np.array([[0, -b[2], b[1]], [b[2], 0, -b[0]], [-b[1], b[0], 0]])
    eps = np.eye(3) - x * np.linalg.inv((1 - 1j * z) * np.eye(3) + 1j * y * cross)
    return eps[:2, :2] - np.outer(eps[:2, 2], eps[2, :2]) / eps[2, 2]


def coupled_reflection(x, freq_hz, y, z, dip_deg, bottom_km, top_km):
    """Reflection matrix of both waves, coupled, at vertical incidence: rows and columns are O and X."""
    k, one = 2 * np.pi * freq_hz / C_KM_S, np.eye(2)
    squares, waves = np.linalg.eig(_transverse(x(top_km), y, z, dip_deg))
    n = np.conj(np.sqrt(np.conj(squares.astype(complex))))
    index = waves @ np.diag(n) @ np.linalg.inv(waves)

    def slope(h, flat):
        r = flat.reshape(2, 2)
        return (0.5j * k * (4 * r + (one + r) @ (_transverse(x(h), y, z, dip_deg) - one) @ (one + r))).ravel()

    start = np.linalg.solve(one + index, one - index).astype(complex).ravel()
    out = solve_ivp(slope, (top_km, bottom_km), start, method="DOP853", rtol=1e-8, atol=1e-10)
    squares, waves = np.linalg.eig(_transverse(1e-6, y, 0.0, dip_deg))
    waves = waves[:, np.argsort(-squares.real)]  # O first
    return np.linalg.inv(waves) @ out.y[:, -1].reshape(2, 2) @ waves
