# One dimension: straight up

A wave of 7 MHz goes straight up into a parabolic layer with a critical frequency of 9 MHz. This is the smallest case of ray tracing: height is the only
coordinate, and without a magnetic field the answer is known in closed form.

With a magnetic field there are two waves. The refractive index of each falls from 1 at the bottom of the layer to 0 where the wave turns (middle). The
O wave turns where the plasma frequency (left) equals the wave frequency. The X wave turns lower. The dotted lines mark both heights.

Where the index is small, a pulse is slow. So the echo comes late, and the height that a sounder reads from the delay, the virtual height, is larger than the
true one (right). Each marker is one frequency, from 1 to 8.5 MHz in steps of 0.5 MHz. The line is the closed form
$h' = h_0 + \tfrac12 y_m\, r \ln\frac{1 + r}{1 - r}$ with $r = f/f_c$, the base $h_0$ and the half thickness $y_m$ (Davies 1990, chapter 5).

![One dimension: straight up](../_static/figures/one_dimension_height.png)

At the same true height the O wave is later than a wave without a field, and the X wave a little later too. At the same frequency the X echo comes first, because it
turns lower.

It prints:

```{literalinclude} output/one_dimension_height.txt
:language: none
```

**Limits.** Collisions are left out, also in the delay. The magnetic field is the same at all heights. [The ionogram](vertical_ionogram.md) has two layers and a
dipole field. How the index follows from the density is on the page [Rays](../theory/rays.md).

## The script

```{literalinclude} ../../examples/one_dimension_height.py
:language: python
:lines: 3-
```
