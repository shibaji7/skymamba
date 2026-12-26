# Nine beams over three hops

A radar in Puerto Rico turns its beam from 14 degrees west to 34 degrees east of north, at one elevation of 20 degrees. Each O ray at 12 MHz makes three hops under the same travelling
disturbance as in [the fan](fan_of_hops_in_3d.md).

Without the disturbance the third landings lie nearly on a circle, 3459 to 3470 km away; the small difference is the magnetic field. With it they lie between 3266 and 3548 km,
and one beam lands 212 km from where it would have. Each hop starts from where the one before was pushed, so the shifts of the hops add up.

![Nine beams over three hops](../_static/figures/beam_sweep_in_3d.png)

It prints:

```{literalinclude} output/beam_sweep_in_3d.txt
:language: none
```

**Limits.** Each beam is one ray; a real beam is some degrees wide. Heights are drawn twice as large as they are. The magnetic field is the same everywhere, and the rays are O on every hop.

## The script

```{literalinclude} ../../examples/beam_sweep_in_3d.py
:language: python
:lines: 3-
```
