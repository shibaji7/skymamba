# Ionograms and usable frequencies

What an ionosonde or a radio link sees: vertical ionograms with sporadic E, oblique ionograms, the maximum usable frequency of a path, the
skip distance and the coverage. Every tool gives a `Table` or a small record; a frequency without a ray gives no row, not an error.

```python
from skymamba.ionosphere.analytic import ChapmanLayer, PerturbedMedium
from skymamba.ionosphere.structures.sporadic_e import SporadicELayer
from skymamba.sounding import muf, oblique_ionogram, skip_distance, vertical_ionogram

es = SporadicELayer(lat_deg=40, lon_deg=-80, foEs_hz=4e6, thickness_km=0.5)
medium = PerturbedMedium(ChapmanLayer(peak_ne_m3=1e12, peak_km=300, scale_km=50, nu_hz=1e3), [es])

vertical = vertical_ionogram(medium, [3e6, 4e6, 5e6], lat_deg=40, lon_deg=-80, modes=["isotropic"])
print(vertical.where(layer="F")["layer_loss_db"])  # what the Es layer costs an echo from above it

path = dict(tx_lat_deg=40, tx_lon_deg=-80, rx_lat_deg=45, rx_lon_deg=-72)
oblique = oblique_ionogram(medium, [8e6, 12e6], hops=(1, 2), absorption="isotropic", **path)
oblique.write_csv("oblique.csv")

best = muf(medium, **path)
print(best.freq_hz, best.layer, best.limit)
nearest = skip_distance(medium, 15e6, azimuth_deg=45, tx_lat_deg=40, tx_lon_deg=-80)
```

**Time.** The rays take nearly all of it. `oblique_ionogram` and `muf` trace several frequencies in one call, `sounding.frequencies_at_once`
of them; more take less time and more memory. In a medium that declares all its thin layers the steps of the tracer can be longer, with the
same landing points: `{"ray2d.max_step_km": 100, "ray2d.max_height_step_km": 20}` took a third of the time under a Chapman layer, and landed
within 1e-8 km. In any other medium such steps can pass a thin layer without a sign.

## With the magnetic field

By default oblique paths ignore the magnetic field. `mode="O"` or `mode="X"` gives the rays of that wave, in a medium that has a field. This part is
experimental.

```python
from skymamba.ionosphere.analytic import ChapmanLayer

magnetised = ChapmanLayer(peak_ne_m3=1e12, peak_km=300, scale_km=50, b_enu_t=(0, 2.2e-5, -4.4e-5))
print(oblique_ionogram(magnetised, [12e6], mode="X", **path)["group_path_km"])
```

`muf`, `skip_distance` and `coverage` take `mode` in the same way. The example [Oblique ionogram with the magnetic field](../examples/oblique_ionogram_with_field.md)
shows the first two. At 14 MHz this layer has a skip distance of 972 km without the field; to the north it is 1003 km for O and 931 km for X, and to the
east 984 and 948 km. `coverage` starts the rays exactly as asked, and its column `beside_km` tells how far beside the great circle they land.
`oblique_ionogram(..., mode="X", absorption="X")` adds the absorption of the wave along its own rays, if the medium has collision rates.

`hops=(1, 2)` works with a `mode` too. Each row is then the same wave on every hop:

```python
print(oblique_ionogram(magnetised, [12e6], mode="O", hops=(1, 2), **path)["hops"])
```

The ground turns a part of each wave into the other, over the sea nearly all of it for low rays along the magnetic meridian ([Several hops](../theory/rays.md#several-hops)).
`mode="both"` gives the mixed paths as well, four for two hops. The column `waves` names the wave on each hop, and `ground_loss_db` tells what the ground costs:

```python
table = oblique_ionogram(magnetised, [12e6], mode="both", hops=2, ground="sea", **path)
print(table["waves"], table["ground_loss_db"])
```

`ground` is `"wet"` unless you choose `"sea"`, `"medium_dry"`, `"very_dry"` or your own `skymamba.physics.ground.Ground`. See the example
[O on one hop, X on the next](../examples/mixed_o_and_x_hops.md).

It takes longer: a MUF of the O wave over 1000 km took 7 s without the field, 20 s with a dipole field, and 43 s with the full
`IgrfField`. In a medium that does not declare its thin layers, the steps are shorter and it takes up to three times as long.

**Left out.** Power at the receiver: the focusing of rays, antennas and noise are not part of these tables. `free_space_loss_db` counts the
group path as if it were a straight line, `absorption_db` is the absorption, and `ground_loss_db`, with a `mode`, the loss at the ground.

## Vertical ionogram

```{eval-rst}
.. automodule:: skymamba.sounding.vertical
   :members:
   :exclude-members: Slab, WithoutLayer
```

## Oblique ionogram

```{eval-rst}
.. automodule:: skymamba.sounding.oblique
   :members:
```

## Maximum usable frequency

```{eval-rst}
.. automodule:: skymamba.sounding.usable
   :members:
```

## Skip distance and coverage

```{eval-rst}
.. automodule:: skymamba.sounding.landing
   :members:
```

## Names of the layers

```{eval-rst}
.. automodule:: skymamba.sounding._layers
   :members: Layer
```

## Tables

```{eval-rst}
.. automodule:: skymamba.sounding.table
   :members: Table, read_table
```
