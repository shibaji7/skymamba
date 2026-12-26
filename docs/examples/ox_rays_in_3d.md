# Three dimensions: O and X rays

The layer is the same at every place, so without a magnetic field all rays would stay in the vertical plane in which they start. The field of the Earth (IGRF-14) changes
that. It splits the wave into O and X, and the energy of each does not travel along its wave normal.

Left: rays at 8.5 MHz leave one place in twelve directions, all at 75 degrees elevation. Near the top the O rays are pushed towards the magnetic pole and the X rays away
from it. The deviation is largest for rays across the field. A ray that leaves along the horizontal part of the field stays in its plane (grey line).

Right: the ray to the east. O and X part in height, and land 37 km apart. The O ray swings 6 km to the north and comes back, but not quite: it lands 1.4 km beside its
plane.

![Three dimensions: O and X rays](../_static/figures/ox_rays_in_3d.png)

The angle between ray and wave normal is almost 28 degrees near the top of the O ray. At low elevations all this is much smaller.

It prints:

```{literalinclude} output/ox_rays_in_3d.txt
:language: none
```

**Limits.** Collisions do not bend the rays. X rays need a frequency above the gyrofrequency. At exactly vertical incidence along the field the O ray is singular, see
[O and X rays](../api/raytrace_magnetoionic.md).

## The script

```{literalinclude} ../../examples/ox_rays_in_3d.py
:language: python
:lines: 3-
```
