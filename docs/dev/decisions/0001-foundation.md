# 1. Foundation (2026-12-23)

- **PHaRLAP is not included**, and is never downloaded.
- **LGPL-3.0-or-later.** No GPL-only dependency.
- **`src/` layout**, so tests cannot pick up another copy by accident.
- **Contracts are frozen.** Solvers read a `Medium` and nothing else. They exchange `RayPath` and `WaveField`.
- **A structure multiplies and adds** density. Multiplying alone cannot make a sporadic-E layer at night, when the background is almost empty.
- **Spherical Earth**, radius 6371 km. An ellipsoid changes ranges by up to about 0.3 %; it can be added behind the same contracts.
- **Parameters in TOML**, as in SCUBAS and SQUITTER. Physical constants stay in `constants.py` (CODATA). Coefficients and solver defaults are in `defaults/*.toml`; functions take `params=None`.
