# Ionogram, O and X

An E and an F2 layer above one place, in a dipole field. `ionogram` gives the virtual height of the O and the X echo at each frequency, and
`layer_peaks` the critical frequencies.

The X trace ends higher in frequency than the O trace, by about half the gyrofrequency. Both rise steeply near a critical frequency, where the wave is slow.
The dip of the density between the layers is not visible from the ground: the traces jump over it.

![Ionogram, O and X](../_static/figures/vertical_ionogram.png)

It prints:

```{literalinclude} output/vertical_ionogram.txt
:language: none
```

**Limits.** Collisions are ignored, also in the delay. The curves stop where the sampled frequencies end; the true virtual height at a critical frequency has no limit.

## The script

```{literalinclude} ../../examples/vertical_ionogram.py
:language: python
:lines: 3-
```
