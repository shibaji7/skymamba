# Plasma bubble and scintillation

A bubble 100 km wide on the magnetic equator, leaning to the west, 556 km east of the transmitter. It holds 1 % of the density around it.

Upper panel: rays at 15 MHz along the equator. The four rays from 22 to 31 degrees would land without the bubble. With it they escape.

Lower panel: the intensity on the ground of a 250 MHz wave that comes straight down through the same bubble, now with irregularities of 20 % in
its walls. S4 falls with the frequency.

![Plasma bubble and scintillation](../_static/figures/plasma_bubble.png)

It prints:

```{literalinclude} output/plasma_bubble.txt
:language: none
```

**Limits.** One seed is one case: `ensemble_s4` gives the mean of many. The rays do not see the irregularities in this example. A bubble without the lean has
walls that stand along the wave. They focus it inside the layer, the package warns, and the method is then not accurate.

## The script

```{literalinclude} ../../examples/plasma_bubble.py
:language: python
:lines: 3-
```
