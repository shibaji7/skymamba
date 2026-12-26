# Which solver

Start from the size of what you study, compared with the wavelength (10 MHz: 30 m) and with the first Fresnel zone, `sqrt(wavelength × distance)`
(10 MHz, 1000 km: 5.5 km). Rays need structure that is large compared with both.

| Question | Solver | Reads | Extent |
|---|---|---|---|
| Echoes straight up, O and X, ionograms, critical frequencies | `raytrace.vertical` | a medium | one place |
| Fans of rays in one vertical plane | `raytrace.ray2d` | a medium | thousands of km |
| Rays where the density changes across the path | `raytrace.ray3d` | a medium | thousands of km |
| O and X rays in the magnetic field, whose energy does not follow the wave normal | `raytrace.magnetoionic` | a medium with a field | thousands of km |
| All rays between two places | `raytrace.homing` | a medium | one hop |
| Ionograms with sporadic E, oblique ionograms, MUF, skip distance | `sounding` | a medium | up to 3000 km |
| Several hops | `raytrace.multihop` | a medium and any of the tracers | |
| Loss by collisions, straight up or along a ray | `absorption` | a medium with collision rates | |
| Reflection of a level layer, exactly: thin layers, partial reflection, conversion between polarisations | `fullwave.layers1d` | heights and densities | level layers |
| Field strength along a ray, with focusing | `raytrace.focusing` | a medium | thousands of km |
| Scintillation at VHF and above | `scintillation`, `fullwave.phase_screen` | a medium with irregularities | hundreds of km |

## Two or three dimensions

`trace_plane` and `ray3d.trace` give the same rays where the density does not change across the plane. Where it does, `trace_plane` leaves the
sideways push out, but it estimates it: `ray.meta["sideways_km"]`. A warning is given above 3 km. Then use three dimensions.

## With or without the magnetic field

`ray2d` and `ray3d` leave the magnetic field out. That is a good first picture at oblique incidence and well above the critical frequency. Near
the critical frequency, and close to the vertical, O and X part. Use `raytrace.vertical` for echoes from straight above and
[`raytrace.magnetoionic`](../api/raytrace_magnetoionic.md) for oblique rays.
`sounding.muf` and `sounding.oblique_ionogram` take `mode="O"` or `mode="X"`: on paths of 1000 km the field moved the MUF by 1 to 2.5 % in our tests.

`absorption_along_ray` takes rays with and without the field: an O or X ray gets the loss of its own wave. `doppler_shift_hz` accepts only rays without the field today.

## When rays fail

**Structure as small as the wavelength or the Fresnel zone.** A ray cannot be partly reflected, tunnel through a thin layer, or go round an
obstacle. A thin sporadic-E layer reflects a part of a wave above foEs, and the ray says "through". See the
[sporadic-E example](../examples/sporadic_e.md).

**Caustics.** Where neighbouring rays cross, for example at the edge of the skip zone, the intensity of a ray tube goes to infinity. The true
field is large and finite. `raytrace.focusing` gives the field strength of a ray from the spreading of its neighbours, and gives none
close to a caustic.

**Chaotic rays.** Under a rippled layer a small change of the launch angle grows at every reflection. One ray then says little, even if it is
computed exactly. Look at a fan of close rays before you use one:

```python
from skymamba.ionosphere.analytic import ChapmanLayer, PerturbedMedium
from skymamba.ionosphere.structures.sporadic_e import SporadicELayer
from skymamba.raytrace.ray2d import trace_plane
from skymamba.tools.geo import distance_km

night = ChapmanLayer(peak_ne_m3=3e11, peak_km=320.0, scale_km=50.0)
place = {"lat_deg": 0.0, "lon_deg": 0.0}
level = SporadicELayer(**place, foEs_hz=5e6)
rippled = SporadicELayer(**place, foEs_hz=5e6, billow_amplitude_km=0.5, billow_wavelength_km=10.0, billow_azimuth_deg=90.0)

for name, layer in (("level", level), ("rippled", rippled)):
    medium = PerturbedMedium(night, [layer])
    rays = trace_plane(medium, 6e6, [30.0, 30.05, 30.1, 30.15], 90.0, tx_lat_deg=0.0, tx_lon_deg=0.0)
    print(name, [round(float(distance_km(0.0, 0.0, ray.lat_deg[-1], ray.lon_deg[-1]))) for ray in rays], "km")
```

```text
level [349, 349, 348, 347] km
rippled [285, 270, 258, 248] km
```

These rays leave 0.05 degrees apart. Under the level layer they land less than 1 km apart. Under ripples of 0.5 km they land up to 15 km
apart. The ripple is 10 km long, not much more than the Fresnel zone, so rays alone do not give the field there.

**Layers that nobody declared.** A tracer sees only the points where it asks. It can step over a layer that is thinner than its step. The
media and structures of skymamba declare their thin layers. [Your own must do so too](ionosphere.md#declare-thin-layers).
