# Notice

skymamba is licensed under the **GNU Lesser General Public License, version 3 or (at your option) any later version**
(`LGPL-3.0-or-later`). The text is in `LICENSE`. The LGPL adds permissions to the GNU General Public License, version 3, whose text
is in `COPYING`. Every Python file names the licence in its header.

## Coefficients of the magnetic field

`skymamba/data/IGRF14.shc` holds the coefficients of the International Geomagnetic Reference Field, 14th generation, published by the
International Association of Geomagnetism and Aeronomy (IAGA), <https://doi.org/10.5281/zenodo.14012302>. The file is unchanged. It was taken
from the package `ppigrf` 2.2.0 (MIT licence, copyright (c) 2021 Karl M. Laundal) and holds the same numbers as `igrf14coeffs.txt` of IAGA.

## Land and coastlines

`skymamba/data/land_50m.npz` holds the outlines of land and of the larger lakes at 1:50 million from Natural Earth
(<https://www.naturalearthdata.com>), which are in the public domain. `scripts/make_map_data.py` made it: the points are rounded to
1/180 degree, and lakes below 300 km² are left out.

## MSIS

skymamba does not contain the MSIS model. The optional extra `msis` installs `pymsis`. Its Python code is under the MIT licence, but the
MSIS code of the U.S. Naval Research Laboratory (NRL) that it runs has its own licence: research, academic and non-profit use is allowed,
commercial use is not without contacting NRL. Read it before you use this extra:
<https://github.com/SWxTREC/pymsis/blob/main/MSIS2_LICENSE>. Nothing else in skymamba needs MSIS.

## PHaRLAP

skymamba does not contain PHaRLAP or any part of it.
