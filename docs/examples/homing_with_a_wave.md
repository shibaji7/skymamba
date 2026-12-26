# Between two places, with a travelling disturbance

`home` finds the rays that join two places, and `follow` finds the same rays again at later times without a new search. Here a travelling disturbance goes by, with an amplitude of 10 %, 300 km between crests, and a period of
30 minutes. It moves to the south-east, across the path. So the rays leave the great circle, and the azimuth swings by about three degrees.

The Doppler shift is found in two ways. The line is `doppler_shift_hz`, an integral along one ray. The points come from the change of the phase path
between two times two minutes apart. They do not use the first, so the agreement is a check.

![Between two places, with a travelling disturbance](../_static/figures/homing_with_a_wave.png)

It prints:

```{literalinclude} output/homing_with_a_wave.txt
:language: none
```

**Limits.** The ionosphere stands still while a ray is on its way. The example searches elevations from 20 to 36 degrees only, at the first time only: a
ray that appears later would not be seen (`search_every`).
The [limits of the search](../api/raytrace3d.md) are worth reading before you use homing on strong structure.

## The script

```{literalinclude} ../../examples/homing_with_a_wave.py
:language: python
:lines: 3-
```
