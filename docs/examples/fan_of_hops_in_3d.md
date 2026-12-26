# A fan of three hops in three dimensions

O rays at 12 MHz leave Puerto Rico a little east of north, at elevations from 8 to 35 degrees, and are reflected twice by the ground. The ionosphere has a travelling disturbance of 12 %, with
500 km from crest to crest, and the wall shows its plasma frequency above the path.

The steeper a ray starts, the shorter its hops. The ray at 8 degrees comes down in Greenland, 5700 km away; the one at 35 degrees has made three hops after 2250 km. The disturbance
also pushes the rays sideways: after three hops they land 28 to 81 km to the right of the path.

![A fan of three hops in three dimensions](../_static/figures/fan_of_hops_in_3d.png)

It prints:

```{literalinclude} output/fan_of_hops_in_3d.txt
:language: none
```

## Turn it

The same scene from `interactive_globe`. Drag to turn it, scroll to zoom, and point at a ray for its range, height and group path. Here all hops have one colour.
(It loads plotly from the network.)

```{raw} html
<iframe src="../../_static/figures/fan_of_hops_in_3d.html" title="A fan of three hops, interactive" loading="lazy"
        style="width: 100%; height: 480px; border: 1px solid #ddd;"></iframe>
```

**Limits.** Heights are drawn three times as large as they are. The magnetic field is the same everywhere, which over 5700 km the field of the Earth is not. The rays are O on every hop; for the
part that the ground turns into X see [O on one hop, X on the next](mixed_o_and_x_hops.md).

## The script

```{literalinclude} ../../examples/fan_of_hops_in_3d.py
:language: python
:lines: 3-
```
