# Your own ionosphere

Take the first of these that fits.

## Numbers on a grid

You have densities. Use the class for their shape:

| Your data | Class |
|---|---|
| a profile with height | `ProfileMedium(alt_km, ne_m3)` |
| a vertical plane along a great circle | `SliceMedium(lat, lon, azimuth, range_km, alt_km, ne_m3)` |
| latitude, longitude, height, and optionally time | `GridMedium(lat_deg, lon_deg, alt_km, ne_m3, time_s=...)` |

```python
import datetime as dt

import numpy as np

from skymamba.ionosphere.magnetic_field import DipoleField
from skymamba.ionosphere.medium import ProfileMedium

alt_km = np.arange(90.0, 500.0, 5.0)
ne_m3 = 8e11 * np.exp(-(((alt_km - 300.0) / 70.0) ** 2)) + 1e11 * np.exp(-(((alt_km - 110.0) / 12.0) ** 2))
medium = ProfileMedium(alt_km, ne_m3, nu_hz=1e3 * np.exp(-(alt_km - 110.0) / 40.0), b_enu_t=DipoleField(dt.datetime(2024, 6, 1)))
```

The logarithm of the density is interpolated with smooth curves. The gradient that a ray needs is the exact derivative of that curve.

- Below the lowest level there is free space. Start the grid where the density is small and rises with height.
- Beside a `GridMedium` or `SliceMedium`, and outside its times, nothing is known: the state is NaN at every height, also on the ground. A ray that crosses a side ends there with `LEFT_GRID`, and a transmitter outside is refused with a `GridError`, even if the ray would fly into the grid. Take a grid that covers the transmitter, the receiver and the path between them.
- Put at least four grid points across a wall, for example of a bubble. With two, the density beside a steep oblique wall came out up to 30 % too high in our tests.
- `nu_hz` is the momentum-transfer frequency, see [the conventions](concepts.md#conventions).
- Closely spaced levels are declared as a thin layer for you.

For model files and IRI see [the next page](models.md).

## A formula

If the density depends on height only, write a profile. Everything else is done by the base class:

```python
from dataclasses import dataclass

from skymamba.ionosphere.analytic import LayeredMedium


@dataclass(frozen=True)
class ExponentialBottom(LayeredMedium):
    """Density that grows by e every ``scale_km``, up to a constant value."""

    peak_ne_m3: float = 5e11
    peak_km: float = 250.0
    scale_km: float = 20.0

    def profile(self, alt_km):
        """Density, and its derivative per km."""
        ne = self.peak_ne_m3 * np.exp(np.minimum(alt_km - self.peak_km, 0.0) / self.scale_km)
        return ne, np.where(alt_km < self.peak_km, ne / self.scale_km, 0.0)


print(ExponentialBottom(scale_km=30.0).state(0.0, 0.0, 220.0).ne_m3)
```

```text
183939720585.72116
```

Give the arguments of these classes by name. The first positions belong to the base class (`nu_hz`, `b_enu_t`, `top_km`).

For anything else, write the method `state` yourself. It takes arrays that broadcast, and returns a `MediumState`:

```python
from skymamba.constants import RE_KM
from skymamba.contracts import MediumState
from skymamba.ionosphere.analytic import ChapmanLayer


class Trough:
    """A Chapman layer that loses half of its density around 60 degrees north."""

    layer = ChapmanLayer(peak_ne_m3=6e11, peak_km=320.0, scale_km=50.0)
    centre_deg, width_deg = 60.0, 3.0

    def state(self, lat_deg, lon_deg, alt_km, time_s=0.0):
        lat, lon, alt = np.broadcast_arrays(*(np.asarray(v, dtype=float) for v in (lat_deg, lon_deg, alt_km)))
        base = self.layer.state(lat, lon, alt, time_s)
        dip = 0.5 * np.exp(-0.5 * ((lat - self.centre_deg) / self.width_deg) ** 2)
        dip_per_deg = -dip * (lat - self.centre_deg) / self.width_deg**2
        grad = (1.0 - dip)[..., None] * base.grad_ne_m3_km
        grad[..., 1] -= base.ne_m3 * dip_per_deg / np.radians(RE_KM + alt)  # a degree is longer higher up
        return MediumState(ne_m3=(1.0 - dip) * base.ne_m3, grad_ne_m3_km=grad, dne_dt_m3_s=np.zeros(alt.shape))
```

The rules:

- **Return the exact gradient of the density you return.** A ray follows the gradient, not the density. If the two do not belong together, the
  tracers give an `AccuracyWarning`.
- Zero density below, NaN outside the sides and above the top. The Chapman layer above does this at 1000 km.
- The derivative with time may be zero if you do not need Doppler shifts.
- `nu_hz` and `b_t` are optional. Absorption needs the first, O and X need the second.

Check the gradient against differences before you use the medium:

```python
def check(medium, lat, lon, alt, step_km=0.01):
    """Largest difference between the gradient and central differences, relative to the gradient."""
    given = medium.state(lat, lon, alt).grad_ne_m3_km
    north = np.degrees(step_km / (RE_KM + alt))
    east = north / np.cos(np.radians(lat))
    ends = [((lat, lon + s * east, alt), (lat + s * north, lon, alt), (lat, lon, alt + s * step_km)) for s in (1, -1)]
    high, low = (np.stack([medium.state(*p).ne_m3 for p in points], axis=-1) for points in ends)
    return np.abs((high - low) / (2 * step_km) - given).max() / np.abs(given).max()


lat, alt = np.meshgrid(np.linspace(50.0, 70.0, 9), np.linspace(200.0, 500.0, 9))
print("gradient agrees with differences:", check(Trough(), lat, 0.0 * lat, alt) < 1e-6)
```

```text
gradient agrees with differences: True
```

## Declare thin layers

A tracer asks the medium only at the ends and at a few points inside each step. Steps are at most 1 km high by default. A layer thinner than
about 0.5 km can lie between two of these points, and the ray goes through it without a sign. No error control can notice this.

So a medium or a structure that changes over less than about 1 km has one more method, `thin_layers`. It returns the range of heights and the
shortest distance over which the density changes. The solvers then take short steps there, and only there.

This layer is 200 m thick. Once it declares itself, and once it does not:

```python
from skymamba.contracts import ThinLayer
from skymamba.raytrace.ray2d import trace_plane


class Slab:
    """A parabolic layer from 104.9 to 105.1 km."""

    def state(self, lat_deg, lon_deg, alt_km, time_s=0.0):
        lat, lon, alt = np.broadcast_arrays(*(np.asarray(v, dtype=float) for v in (lat_deg, lon_deg, alt_km)))
        x = (alt - 105.0) / 0.1
        inside = np.abs(x) < 1.0
        grad = np.zeros((*alt.shape, 3))
        grad[..., 2] = np.where(inside, -2.0 * 2e11 * x / 0.1, 0.0)
        ne = np.where(alt > 1000.0, np.nan, np.where(inside, 2e11 * (1.0 - x**2), 0.0))
        return MediumState(ne_m3=ne, grad_ne_m3_km=grad, dne_dt_m3_s=np.zeros(alt.shape))


class DeclaredSlab(Slab):
    """The same, and it says so."""

    def thin_layers(self):
        return (ThinLayer(bottom_km=104.9, top_km=105.1, scale_km=0.1),)


for medium in (Slab(), DeclaredSlab()):
    rays = trace_plane(medium, 7e6, range(5, 31), 90.0, tx_lat_deg=0.0, tx_lon_deg=0.0)
    print(type(medium).__name__, "turned back", sum(ray.landed for ray in rays), "of", len(rays), "rays")
```

```text
Slab turned back 5 of 26 rays
DeclaredSlab turned back 26 of 26 rays
```

All 26 rays should come back. For a patchy or rippled layer give `horizontal_scale_km` as well: a level ray meets the side of a patch.
`PerturbedMedium` collects the layers of its parts.

## Your own structure

A structure has the same form. It returns a `StructureState` with a factor and an added density, their gradients per km, and their rates of
change per second. Use it with any medium through `PerturbedMedium`. The [reference](../api/foundation.md) lists the fields.
