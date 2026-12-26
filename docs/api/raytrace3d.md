# Rays in three dimensions

Isotropic rays on a spherical Earth: tracing, the rays that join two places, and the Doppler shift in an ionosphere that changes with time.

```python
from skymamba.ionosphere.analytic import ChapmanLayer
from skymamba.raytrace.homing import home
from skymamba.raytrace.ray3d import trace

layer = ChapmanLayer(peak_ne_m3=1e12, peak_km=300, scale_km=50)
rays = trace(layer, 10e6, [10, 20, 30], 45.0, tx_lat_deg=40, tx_lon_deg=-80)
links = home(layer, 10e6, tx_lat_deg=40, tx_lon_deg=-80, rx_lat_deg=46, rx_lon_deg=-70)
```

In an ionosphere that changes with time, `follow` finds the rays of the first time again at later times, much faster than a new search. It says
when a ray ends:

```python
from skymamba.raytrace.doppler import doppler_shift_hz
from skymamba.raytrace.homing import follow

for ray in follow(layer, 10e6, [0, 60, 120], tx_lat_deg=40, tx_lon_deg=-80, rx_lat_deg=46, rx_lon_deg=-70):
    shift = [doppler_shift_hz(layer, link.ray) for link in ray.rays]  # zero here: this layer does not change
    print(ray.ended_s, shift)
```

```{eval-rst}
.. automodule:: skymamba.raytrace.ray3d
   :members:
.. automodule:: skymamba.raytrace.homing
   :members:
.. automodule:: skymamba.raytrace.doppler
   :members:
```
