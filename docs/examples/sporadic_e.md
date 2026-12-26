# Sporadic E

Left: rays at 8 MHz under a layer of sporadic E at night, with clouds every 60 km. Where a cloud is dense enough for the angle, the ray comes back. Between
the clouds it goes on to the F layer, which turns the low rays and lets the steep ones escape. One ray is caught between the two layers. The solver
stops it at the longest path allowed, 10 000 km.

Right: the full-wave solution for level layers at vertical incidence. A ray knows only yes or no, with the step at foEs. The wave is partly
reflected on both sides of foEs. The thinner the layer, the wider this range of frequencies.

![Sporadic E](../_static/figures/sporadic_e.png)

It prints:

```{literalinclude} output/sporadic_e.txt
:language: none
```

**Limits.** The clouds are regular waves here; `RandomModulation` gives irregular ones. Rays cannot be partly reflected, so near the edge between
"turned" and "through" the left panel is too sharp. The full-wave solution is for a level layer without a magnetic field and without collisions.

## The script

```{literalinclude} ../../examples/sporadic_e.py
:language: python
:lines: 3-
```
