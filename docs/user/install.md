# Install

skymamba needs Python 3.11 or newer, numpy and scipy.

```bash
pip install skymamba                      # numpy and scipy only
pip install "skymamba[models,plots]"      # with extras
```

For the newest state, or to work on skymamba itself:

```bash
git clone https://github.com/shibaji7/skymamba && cd skymamba
pip install -e ".[models,plots,dev]"
```

## Extras

| Extra | Brings | For |
|---|---|---|
| `models` | PyIRI, xarray, netCDF4, h5py | IRI climatology, and the readers for SAMI3, WACCM-X, GEMINI3D, GITM and WAM-IPE |
| `msis` | pymsis | neutral atmosphere of NRLMSIS 2.1, for collision rates |
| `plots` | matplotlib | `skymamba.plots` and the figures of the examples |
| `plots3d` | matplotlib, plotly | `skymamba.plots3d`: rays over the round Earth, also to turn in a browser |
| `dev`, `docs` | test tools, Sphinx | working on skymamba itself |

Everything else, the solvers included, runs without extras.

An extra is imported when it is first used. If it is missing you get a `MissingDependencyError` with the command that installs it.

## Let skymamba install a missing extra

Set `SKYMAMBA_AUTO_INSTALL=1` in the environment. A missing package is then installed with pip into the running Python at the moment it
is needed, and a warning says so. Only packages that skymamba lists as an extra can be installed this way. This is off by default.

## The licence of MSIS

skymamba is LGPL-3.0-or-later. The extra `msis` is apart from `models` for one reason: the MSIS code of the U.S. Naval Research Laboratory
that `pymsis` runs has its own licence. Research, academic and non-profit use is allowed. Commercial use is not, without contacting NRL.
[Read it](https://github.com/SWxTREC/pymsis/blob/main/MSIS2_LICENSE) before you use the extra. Nothing else in skymamba needs MSIS.

## Check it

```python
import skymamba

print(skymamba.__version__)
```
