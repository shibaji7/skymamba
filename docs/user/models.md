# Model files and IRI

Every reader returns the same thing, a `ModelGrid`: densities in m⁻³ on (time, latitude, longitude, height), with temperatures and neutral
densities if the model has them. From there the steps are always the same:

1. read, for the times you need;
2. cut out a region and one time;
3. add neutral densities and collision rates, if you want absorption;
4. `to_medium`, with a magnetic field if you want O and X.

The extra `models` is needed. Nothing is downloaded: solar flux and Ap are arguments, and you get the model files from their authors.

## IRI

```python
import datetime as dt

import numpy as np

from skymamba.ionosphere.models.iri import iri_grid

when = dt.datetime(2024, 4, 8, 18, 0)
grid = iri_grid([when], np.arange(20.0, 51.0, 5.0), np.arange(-110.0, -69.0, 5.0), np.arange(60.0, 601.0, 5.0), f107=150.0)
print(grid.source, grid.ne_m3.shape)
```

```text
PyIRI (1, 7, 9, 109)
```

This is PyIRI, a climatology: median conditions for a level of solar activity, not the state of a day. Sporadic E is left out. Give the
12-month mean of F10.7.

## Collision rates

The neutral atmosphere comes from NRLMSIS 2.1 through the extra `msis`. [Read its licence first](install.md#the-licence-of-msis).

```python
from skymamba.ionosphere.collisions import with_collisions
from skymamba.ionosphere.magnetic_field import IgrfField
from skymamba.ionosphere.models.msis import add_msis
from skymamba.physics.collision import electron_ion_hz, electron_neutral_hz

grid = add_msis(grid, f107=125.0, f107a=160.0, ap=5.0)
grid = with_collisions(grid, electron_neutral_hz, electron_ion_hz)
medium = grid.to_medium(b_enu_t=IgrfField(when))
```

`f107` is the flux of the day before and `f107a` its mean over 81 days. Without the extra, give `nu_hz` to `GridMedium` yourself.

## Files

```python
from skymamba.ionosphere.models.sami import read_sami

period = (dt.datetime(2024, 4, 7, 0, 30), dt.datetime(2024, 4, 7, 0, 45))
sami = read_sami("my_sami3.nc", start=dt.datetime(2024, 4, 7), period=period)
medium = sami.at(period[0]).region(lat_deg=(-30.0, 30.0), alt_km=(100.0, 400.0)).to_medium()
```

`start` is the UTC time of hour zero of the run, which the file does not say. Give a period: these files can be tens of GB, and then only the
steps around it are read.

```python
from skymamba.ionosphere.models.gitm import read_gitm
from skymamba.ionosphere.models.waccm import read_waccm

gitm = read_gitm("my_gitm.nc")
waccm = read_waccm("my_waccmx.nc", day=dt.datetime(2024, 4, 7), period=None)
```

| Model | Reader | Files | Note |
|---|---|---|---|
| SAMI3 | `sami.read_sami` | netCDF | give the start of the run |
| WACCM-X | `waccm.read_waccm` | netCDF history files | give the day; interpolated from pressure levels to heights |
| GITM | `gitm.read_gitm` | netCDF or IDL save files | starts near 100 km: no D region; `3DALL_*.bin` files are not read |
| GEMINI3D | `gemini.read_gemini` | HDF5, or MATLAB 7.3 files made from it | needs the grid file and the axes you want |
| WAM-IPE | `wamipe.read_wamipe` | netCDF on the geographic grid | starts at 90 km; `IPE_State.apex.*.h5` files are not read |

Each reader was written for the layout of real files, and [its page](../api/ionosphere.md) describes that layout. A file with other names or
units raises a `DataError` that says what was found. Units are never guessed.

A time between two model steps is interpolated linearly, by `ModelGrid.at`. If you keep several times, the medium changes with time and
Doppler shifts follow from it.

[This example](../examples/model_ionosphere.md) goes from IRI, or from a SAMI3 file, to rays and absorption.
