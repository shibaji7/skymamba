# Oblique ionogram with the magnetic field

A link of 1000 km to the north, under one layer with a critical frequency of 9 MHz. In the magnetic field a radio wave splits into an O and an X wave. Each has its own
rays, its own trace on the ionogram, and its own maximum usable frequency (MUF).

Each trace has a nose at its MUF. There the low and the high ray are one; above it nothing arrives. Here the field moves the MUF of the O wave down and that of the X wave
up, so that for a few hundred kilohertz only the X wave gets through. How far apart they are depends on the direction of the path: where the rays run across the
field all the way, the O wave does not feel it at all.

![Oblique ionogram with the magnetic field](../_static/figures/oblique_ionogram_with_field.png)

It prints:

```{literalinclude} output/oblique_ionogram_with_field.txt
:language: none
```

**Limits.** This part is experimental, and X needs a frequency above the gyrofrequency. The markers are the rays that were traced; the
lines only join them. High rays far below the MUF need a launch angle finer than `sounding.finest_step_deg`; they carry little power and are left out.

## The script

```{literalinclude} ../../examples/oblique_ionogram_with_field.py
:language: python
:lines: 3-
```
