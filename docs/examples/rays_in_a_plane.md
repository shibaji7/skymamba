# Rays in a plane

Eleven rays at 14 MHz through a Chapman layer with a critical frequency of 9 MHz. This is the first thing to try with any ionosphere.

Up to 30 degrees a steeper ray lands nearer. The ray at 35 degrees lands farther out again: it is a high ray, which stays long near the peak.
Between them is the skip distance, and no ray lands nearer than that. From 40 degrees on the rays go through.

`plot_section` draws the Earth curved and true to scale. How a ray ended shows in its colour, its line and its marker.

![Rays in a plane](../_static/figures/rays_in_a_plane.png)

It prints:

```{literalinclude} output/rays_in_a_plane.txt
:language: none
```

**Limits.** The layer declares no gradient across the plane, so three dimensions would give the same rays. The magnetic field is left out.

## The script

```{literalinclude} ../../examples/rays_in_a_plane.py
:language: python
:lines: 3-
```
