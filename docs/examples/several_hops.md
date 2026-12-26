# Several hops, from day into night

A ray at 14 MHz leaves the equator to the east at 18 degrees and is reflected twice by the ground. `multihop` traces every hop anew from the place where the one before landed.
It takes any tracer; here it is the one in three dimensions.

Three ionospheres are compared:

- *The same everywhere*: all hops are equal, as they must be.
- *Evening*: to the east the density falls to a half and the layer rises by 40 km. The layer is then a tilted mirror. Each hop comes down flatter than it went up, so the next one is
  longer. The third hop is 1609 km long instead of 1184 km.
- *Evening and wave*: a travelling wave of 10 % moves almost at right angles to the path. It turns the ray by about one degree at each hop, always to the left here. After
  three hops the ray lands 116 km beside the plane, and 304 km short of the ray without the wave.

![Several hops, from day into night](../_static/figures/several_hops.png)

The upper picture shows the first two. Its axes are straight, so rays below the layer look bent although they are not.

It prints:

```{literalinclude} output/several_hops.txt
:language: none
```

**Limits.** The ground is a smooth sphere without losses. The ionosphere stands still while the ray is on its way: 14 ms for 4100 km. After several hops through a wave a ray depends strongly on its launch
angle, see [Which solver](../user/choosing.md).

## The script

```{literalinclude} ../../examples/several_hops.py
:language: python
:lines: 3-
```
