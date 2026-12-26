# Quick start

Four steps: an ionosphere, rays, a structure, a figure. No extra is needed before the figure. The pieces of code on this page run one after
the other.

## An ionosphere

```python
from skymamba.ionosphere.analytic import ChapmanLayer
from skymamba.units import plasma_frequency_hz

layer = ChapmanLayer(peak_ne_m3=1e12, peak_km=300.0, scale_km=50.0)
state = layer.state(lat_deg=40.0, lon_deg=-80.0, alt_km=[100.0, 200.0, 300.0])
print((plasma_frequency_hz(state.ne_m3) / 1e6).round(2), "MHz")
```

```text
[0.   3.   8.98] MHz
```

## Rays

A fan of three elevations at 14 MHz, towards the north-east:

```python
from skymamba.raytrace.ray2d import trace_plane

rays = trace_plane(layer, 14e6, [10.0, 25.0, 45.0], azimuth_deg=45.0, tx_lat_deg=40.0, tx_lon_deg=-80.0)
for ray in rays:
    print(ray.status, f"group path {ray.group_path_km[-1]:.0f} km, top {ray.meta['apex_km']:.0f} km")
```

```text
ground group path 1950 km, top 213 km
ground group path 1249 km, top 240 km
penetrated group path 1522 km, top 1000 km
```

The third ray is not an error. It went through the top of the medium, and its status says so.

## The rays that reach a place

```python
from skymamba.raytrace.homing import home

links = home(layer, 14e6, tx_lat_deg=40.0, tx_lon_deg=-80.0, rx_lat_deg=46.0, rx_lon_deg=-66.0)
for link in links:
    print(
        f"elevation {link.elevation_deg:.2f} deg, azimuth {link.azimuth_deg:.2f} deg, group path {link.ray.group_path_km[-1]:.1f} km"
    )
```

```text
elevation 18.30 deg, azimuth 54.97 deg, group path 1440.0 km
elevation 36.49 deg, azimuth 54.97 deg, group path 1744.9 km
```

These are the low and the high ray. An empty list would mean that the place is in the skip zone.

## A structure

A structure changes any medium. The result is a medium again, so everything above works with it. This is a patch of sporadic E, 100 km wide, on the
way of the second ray:

```python
from skymamba.ionosphere.analytic import PerturbedMedium
from skymamba.ionosphere.structures.sporadic_e import SporadicELayer

patch = SporadicELayer(lat_deg=41.3, lon_deg=-78.2, foEs_hz=7e6, thickness_km=1.0, length_km=100.0, width_km=100.0)
changed = PerturbedMedium(layer, [patch])
for ray in trace_plane(changed, 14e6, [10.0, 25.0, 45.0], azimuth_deg=45.0, tx_lat_deg=40.0, tx_lon_deg=-80.0):
    print(ray.status, f"top {ray.meta['apex_km']:.0f} km")
```

```text
ground top 213 km
ground top 105 km
penetrated top 1000 km
```

The second ray is now turned at the patch. The first passes below it, because it is still low there, and the third is too steep for it.

## A figure

This needs the extra `plots`. Every function returns the axes it drew on.

```python
from skymamba import plots

plane = plots.SectionPlane(lat_deg=40.0, lon_deg=-80.0, azimuth_deg=45.0, range_km=2000.0, top_km=500.0)
ax = plots.plot_section(plane, layer, rays=rays)
ax.figure.savefig("section.png")
```

## Go on

- [One medium for every solver](concepts.md): units, axes and signs. Read this before you trust a number.
- [Which solver](choosing.md) to use for what, and where rays fail.
- [The examples](../examples/index.md), with their figures.
