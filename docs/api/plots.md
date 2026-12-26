# Plots

Figures need matplotlib: `pip install "skymamba[plots]"`.

```python
from skymamba import plots
from skymamba.ionosphere.analytic import ChapmanLayer
from skymamba.raytrace.ray2d import trace_plane

medium = ChapmanLayer(peak_ne_m3=1e12, peak_km=300, scale_km=50)
rays = trace_plane(medium, 12e6, [10, 20, 30], 0.0, tx_lat_deg=0, tx_lon_deg=-60)
plane = plots.SectionPlane(lat_deg=0, lon_deg=-60, azimuth_deg=0, range_km=3000, top_km=600)
with plots.style("column"):  # optional: settings for print
    ax = plots.plot_section(plane, medium, rays=rays)
    ax.figure.savefig("section.pdf")
```

```{eval-rst}
.. automodule:: skymamba.plots
.. autofunction:: skymamba.plots.style
```

## Vertical section

```{eval-rst}
.. automodule:: skymamba.plots.section
   :members: SectionPlane, plot_section, plot_rays
```

## Profile

```{eval-rst}
.. automodule:: skymamba.plots.profile
   :members:
```

## Ground

```{eval-rst}
.. automodule:: skymamba.plots.ground
   :members: plot_landings, plot_map, plot_absorption_map
```

## Ionogram

```{eval-rst}
.. automodule:: skymamba.plots.ionogram
   :members:
```

## Field

```{eval-rst}
.. automodule:: skymamba.plots.field
   :members: plot_field, plot_along_ground
```
