# Two dimensions: the skip distance

A fan of rays at 14 MHz in a vertical plane, under a quasi-parabolic layer with a critical frequency of 9 MHz. For this layer the ground range and the group path of a
ray have a closed form on a spherical Earth (Croft and Hoogasian 1968), so every ray can be checked.

From low elevations upwards a steeper ray lands nearer, until 31.5 degrees. This is the *skip distance*: no ray of one hop lands nearer than 971 km. Steeper rays
go deeper, stay longer near the peak, and land farther out again. Above 36.55 degrees they go through.

So two rays reach every place beyond the skip distance: the *low ray* and the *high ray*. `home` finds both for a receiver at 1500 km. The high ray comes 400 km of group
path, or 1.3 ms, later. Next to penetration the range changes by hundreds of kilometres within a tenth of a degree, which is why the high ray is weak and
hard to aim at.

![Two dimensions: the skip distance](../_static/figures/skip_distance_in_2d.png)

It prints:

```{literalinclude} output/skip_distance_in_2d.txt
:language: none
```

**Limits.** The closed form holds without a magnetic field. The rays that `home` finds are rays of one hop. At the skip distance itself the low and the high ray merge; the field there is not that of a single ray, see
[Which solver](../user/choosing.md).

## The script

```{literalinclude} ../../examples/skip_distance_in_2d.py
:language: python
:lines: 3-
```
