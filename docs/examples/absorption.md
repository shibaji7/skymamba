# Absorption

D and E layers that follow the Sun, and collisions that fall with the pressure.

The upper panel shows the loss collected along four rays at 14 MHz. Almost all of it is collected below 120 km, in the D and lower E region,
on the way up and again on the way down. The loss falls quickly with the frequency, and X loses more than O.

The lower panel is a map for echoes from straight above at 5 MHz. The Sun stands over 10° N. Without the magnetic field the largest loss is there. For the
O wave it is farther south, near the magnetic equator. There the field is level, lies across the way of the wave, and does not reduce its loss.

![Absorption](../_static/figures/absorption.png)

It prints:

```{literalinclude} output/absorption.txt
:language: none
```

**Limits.** The ionosphere and the collision rates of this example are rough: take [IRI and MSIS](../user/models.md) for real work. O and X along a ray
use the path of the wave without the field, see [the limits](../user/limits.md). The spreading of the rays is not part of the loss.

## The script

```{literalinclude} ../../examples/absorption.py
:language: python
:lines: 3-
```
