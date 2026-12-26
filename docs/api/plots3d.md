# Plots in three dimensions

Rays and power over the round Earth: `pip install "skymamba[plots3d]"`. The figures need matplotlib only; `interactive_globe` also needs plotly. Both are loaded when
you first use them, and `skymamba.plots` does not load this part.

```python
from skymamba import plots3d
from skymamba.ionosphere.analytic import ChapmanLayer
from skymamba.raytrace.ray3d import trace

medium = ChapmanLayer(peak_ne_m3=1e12, peak_km=300, scale_km=50)
rays = trace(medium, 12e6, [10, 20, 30], 30.0, tx_lat_deg=30, tx_lon_deg=-85)
view = plots3d.GlobeView(lat_deg=30, lon_deg=-85, azimuth_deg=30, range_km=3000, top_km=500)
ax = plots3d.plot_globe(view, medium, rays=rays)
ax.figure.savefig("globe.png", dpi=200)
```

| Add to the scene | With |
|---|---|
| rays of another kind, in one colour | `plot_rays` |
| the field of view of a radar, the path of an eclipse, stations, borders | `plot_line` |
| values on the ground: absorption, the part of the Sun that is covered | `plot_map` |
| the shape of a wave, a tilt or a bubble | `plot_surface` |
| power of a wave above the path | `plot_power_on_wall` |
| power on the ground, known over an area | `plot_power_on_ground` |
| power on the ground, known along the path only | `plot_beam_on_ground` |
| anything else | `ax.plot(*view.xy(lat, lon, alt_km))` |

[An example](../examples/rays_over_the_earth.md) uses most of them.

```{eval-rst}
.. automodule:: skymamba.plots3d
```

## Scene

```{eval-rst}
.. automodule:: skymamba.plots3d.globe
   :members: GlobeView, plot_globe, plot_rays, plot_line, plot_map, plot_surface, surface_height_km
```

## Power

```python
import numpy as np

range_km, alt_km = np.linspace(0, 3000, 301), np.linspace(0, 500, 101)
distance_km = np.hypot(range_km, alt_km[:, None] + 1)
power_db = -20 * np.log10(distance_km / 300)
ax = plots3d.plot_globe(view)
plots3d.plot_power_on_wall(view, range_km, alt_km, power_db, zero="the wave 300 km away", ax=ax)
```

For a solver that wants places, `view.places(range_km, right_km)` gives latitudes and longitudes.

```{eval-rst}
.. automodule:: skymamba.plots3d.power
   :members: plot_power_on_wall, plot_power_on_ground, plot_beam_on_ground
```

## In a browser

`interactive_globe(view, power_on_wall=(range_km, alt_km, power_db), zero="...")` draws power too, and `power_on_ground` a map on the ground. Point at a place to read its power.

```{eval-rst}
.. automodule:: skymamba.plots3d.interactive
   :members: interactive_globe
```

## Land and sea

```{eval-rst}
.. automodule:: skymamba.tools.land
   :members: is_land, coastlines
```
