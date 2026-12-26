# Vertical sounding and rays in a plane

Echoes of a sounder that looks straight up, isotropic rays in the great-circle plane of the transmitter, and paths of several hops.

```python
from skymamba.contracts import Mode
from skymamba.ionosphere.analytic import ChapmanLayer
from skymamba.raytrace.ray2d import trace_plane
from skymamba.raytrace.vertical import ionogram

layer = ChapmanLayer(peak_ne_m3=1e12, peak_km=300, scale_km=50)
# the layer has no magnetic field; with one, leave out `modes` for O and X
gram = ionogram(layer, [3e6, 5e6, 7e6], modes=[Mode.ISOTROPIC], lat_deg=40, lon_deg=-80)
rays = trace_plane(layer, 10e6, [10, 20, 30], 45.0, tx_lat_deg=40, tx_lon_deg=-80)
# six rays, two frequencies at three elevations: faster in one call than in two
many = trace_plane(layer, [[8e6], [10e6]], [10, 20, 30], 45.0, tx_lat_deg=40, tx_lon_deg=-80)
```

## Vertical sounding

```{eval-rst}
.. automodule:: skymamba.raytrace.vertical
   :members:
```

## Rays in a plane

```{eval-rst}
.. automodule:: skymamba.raytrace.ray2d
   :members: trace_plane, trace_each
```

## Several hops

```{eval-rst}
.. automodule:: skymamba.raytrace.multihop
   :members:
```
