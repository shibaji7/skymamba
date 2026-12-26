# O and X rays

Rays of the ordinary and the extraordinary wave in the magnetic field. The ray and its wave normal have different directions.

```python
from skymamba.contracts import Mode
from skymamba.ionosphere.analytic import ChapmanLayer
from skymamba.raytrace.homing import home
from skymamba.raytrace.magnetoionic import trace

layer = ChapmanLayer(peak_ne_m3=1e12, peak_km=300, scale_km=50, b_enu_t=(0, 2e-5, -4e-5))
rays = trace(layer, 10e6, [10, 20, 30], 45.0, mode=Mode.O, tx_lat_deg=40, tx_lon_deg=-80)
angle = rays[0].meta["ray_normal_angle_deg"]
links = home(layer, 10e6, mode=Mode.X, tx_lat_deg=40, tx_lon_deg=-80, rx_lat_deg=46, rx_lon_deg=-70)
```

```{eval-rst}
.. automodule:: skymamba.raytrace.magnetoionic
   :members: trace, trace_one
```
