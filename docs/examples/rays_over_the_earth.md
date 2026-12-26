# Rays over the Earth, in three dimensions

A travelling disturbance goes south over North America, and rays at 11 MHz go to the north-east. The disturbance is at an angle to the path, so it pushes
the rays sideways. That needs `ray3d`: rays in a plane cannot leave it.

The wall shows the plasma frequency above the path. It stands at the far edge of the ground, so that it hides no ray. The striped surface is where the
plasma frequency reaches 7.5 MHz: the crests and troughs of the wave. Black rays leave along the path at elevations from 8 to 54 degrees. Brown rays all
leave at 14 degrees, in seven directions. Their landings would lie on a circle without the wave.

![Rays over the Earth](../_static/figures/rays_over_the_earth.png)

It prints:

```{literalinclude} output/rays_over_the_earth.txt
:language: none
```

## Turn it

The same scene from `interactive_globe`. Drag to turn it, scroll to zoom, and point at a ray for its range, height and group path. A click in the legend
hides a part. (It loads plotly from the network.)

```{raw} html
<iframe src="../../_static/figures/rays_over_the_earth.html" title="Rays over the Earth, interactive" loading="lazy"
        style="width: 100%; height: 480px; border: 1px solid #ddd;"></iframe>
```

**Limits.** Heights are drawn twice as large as they are, and the label says so. Rays in free space are therefore not straight here; use `height_scale=1` for true
proportions, or the [flat section](rays_in_a_plane.md). The magnetic field is left out.

## The script

```{literalinclude} ../../examples/rays_over_the_earth.py
:language: python
:lines: 3-
```
