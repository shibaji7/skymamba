# Two hops of O and X in three dimensions

A transmitter in Puerto Rico sends 12 MHz up at 44 degrees, a little east of north, under a travelling disturbance. The O and the X wave separate, and come down 69 km apart. The sea
reflects each as a sum of both, so four rays go on and land in four places.

![Two hops of O and X in three dimensions](../_static/figures/several_hops_in_3d.png)

It prints:

```{literalinclude} output/several_hops_in_3d.txt
:language: none
```

The black line is the great circle of the launch. The rays land 68 to 132 km to its right: the disturbance pushes them, and the magnetic field a little too. At this steep
angle the waves mostly stay what they were, and the mixed rays are 20 dB weaker. For low rays it can be the other way round: see
[O on one hop, X on the next](mixed_o_and_x_hops.md).

**Limits.** All four start in the same direction. A receiver in one place gets four rays that start in different directions: `oblique_ionogram(..., mode="both")` finds them.

## The script

```{literalinclude} ../../examples/several_hops_in_3d.py
:language: python
:lines: 3-
```
