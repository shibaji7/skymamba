<p align="center"><img src="https://raw.githubusercontent.com/shibaji7/skymamba/main/docs/_static/logo-wordmark.svg" alt="skymamba" width="420"></p>

HF radio propagation through a structured ionosphere: ray tracing, absorption, scintillation and full-wave solvers that share one description of the
ionosphere.

[![tests](https://github.com/shibaji7/skymamba/actions/workflows/tests.yml/badge.svg?branch=main)](https://github.com/shibaji7/skymamba/actions/workflows/tests.yml)
[![build](https://github.com/shibaji7/skymamba/actions/workflows/build.yml/badge.svg?branch=main)](https://github.com/shibaji7/skymamba/actions/workflows/build.yml)
[![docs](https://github.com/shibaji7/skymamba/actions/workflows/docs.yml/badge.svg?branch=main)](https://github.com/shibaji7/skymamba/actions/workflows/docs.yml)
[![security](https://github.com/shibaji7/skymamba/actions/workflows/security.yml/badge.svg?branch=main)](https://github.com/shibaji7/skymamba/actions/workflows/security.yml)
[![Read the Docs](https://readthedocs.org/projects/skymamba/badge/?version=latest)](https://skymamba.readthedocs.io/en/latest/)
[![PyPI](https://img.shields.io/pypi/v/skymamba.svg?label=pypi)](https://pypi.org/project/skymamba/)
[![codecov](https://codecov.io/gh/shibaji7/skymamba/branch/main/graph/badge.svg)](https://codecov.io/gh/shibaji7/skymamba)
[![Licence: LGPL v3+](https://img.shields.io/badge/licence-LGPL--3.0--or--later-blue.svg)](https://github.com/shibaji7/skymamba/blob/main/LICENSE)

> [!WARNING]
> **Status: alpha.** Research software, version 0.x. The solvers are checked against theory and against each
> other, not yet against measurements. Names and numbers may still change.

```python
from skymamba import plots
from skymamba.ionosphere.analytic import ChapmanLayer
from skymamba.raytrace.ray2d import trace_plane

layer = ChapmanLayer(peak_ne_m3=1e12, peak_km=300.0, scale_km=50.0)
rays = trace_plane(layer, 14e6, range(5, 56, 5), azimuth_deg=45.0, tx_lat_deg=40.0, tx_lon_deg=-80.0)

plane = plots.SectionPlane(lat_deg=40.0, lon_deg=-80.0, azimuth_deg=45.0, range_km=2600.0, top_km=500.0)
ax = plots.plot_section(plane, layer, rays=rays)
ax.figure.savefig("rays.png")
```

![Rays at 14 MHz through a Chapman layer](https://raw.githubusercontent.com/shibaji7/skymamba/main/docs/_static/figures/rays_in_a_plane.png)

The first ray lands 2446 km away and the skip distance is just below 1000 km. Rays steeper than 35 degrees escape
([the whole example](https://github.com/shibaji7/skymamba/blob/main/docs/examples/rays_in_a_plane.md)).

## What works now

| | |
|---|---|
| **Ionosphere** | formulas, profiles and grids; IRI (PyIRI); readers for SAMI3, WACCM-X, GEMINI3D, GITM and WAM-IPE; collision rates with MSIS; dipole and IGRF fields |
| **Structures** | travelling disturbances, sporadic E, plasma bubbles, random irregularities, on any of these ionospheres |
| **Rays** | in a plane and in three dimensions, without the magnetic field or for O and X; homing between two places; several hops; Doppler shift; vertical ionograms for O and X |
| **Sounding** | ionograms with sporadic E and what is seen through it, oblique ionograms, MUF, skip distance and coverage, also for the O and X waves (experimental) |
| **Absorption** | straight up and along a ray, also of the O and X waves; Appleton-Hartree or Sen-Wyller; maps |
| **Full wave** | level layers (exact) and phase screens |
| **Scintillation** | S4, sigma-phi and spectra behind irregularities, by phase screens |
| **Figures** | sections with rays, ionograms, profiles, maps, fields |

Every solver takes the same `Medium`, so they can be compared on the same ionosphere. What is planned is in [ROADMAP.md](https://github.com/shibaji7/skymamba/blob/main/ROADMAP.md).
Read [the known limits](https://github.com/shibaji7/skymamba/blob/main/docs/user/limits.md) before you use a result.

## Installing

```bash
pip install skymamba                    # core: numpy and scipy only
pip install "skymamba[models,plots]"    # IRI and the readers for model files; figures
pip install "skymamba[plots3d]"         # figures over the round Earth
pip install "skymamba[msis]"            # MSIS neutral atmosphere: research and academic use only, see NOTICE.md
```

Extras are loaded when they are first used. If one is missing you get the command to install it. Set `SKYMAMBA_AUTO_INSTALL=1` to let skymamba install
it for you at that moment; this is off by default. Python 3.11 or newer.

## Documentation

It is at <https://skymamba.readthedocs.io>, and in the folder [docs/](https://github.com/shibaji7/skymamba/blob/main/docs/index.md); `make docs` builds it.
[Quick start](https://github.com/shibaji7/skymamba/blob/main/docs/user/quickstart.md) ·
[Units and conventions](https://github.com/shibaji7/skymamba/blob/main/docs/user/concepts.md) ·
[Which solver](https://github.com/shibaji7/skymamba/blob/main/docs/user/choosing.md) ·
[Your own ionosphere](https://github.com/shibaji7/skymamba/blob/main/docs/user/ionosphere.md) ·
[Examples](https://github.com/shibaji7/skymamba/blob/main/docs/examples/index.md) ·
[Changelog](https://github.com/shibaji7/skymamba/blob/main/CHANGELOG.md)

## Developing and citing

`make env && make dev && make qa`, see [CONTRIBUTING.md](https://github.com/shibaji7/skymamba/blob/main/CONTRIBUTING.md). To cite skymamba see [CITATION.cff](https://github.com/shibaji7/skymamba/blob/main/CITATION.cff) and
[this page](https://github.com/shibaji7/skymamba/blob/main/docs/user/citing.md).

Licence: LGPL-3.0-or-later, see [NOTICE.md](https://github.com/shibaji7/skymamba/blob/main/NOTICE.md). skymamba does not contain PHaRLAP. It is not related to `mamba`, the package manager for conda.
