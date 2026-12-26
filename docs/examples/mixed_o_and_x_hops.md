# O on one hop, X on the next

Two hops of 1300 km over the sea at 16 MHz. The sea reflects an O wave as a sum of O and X, and an X wave too, so a path of two hops has four kinds of rays: O+O, O+X, X+O
and X+X. All four exist. Which of them carry the power depends on the direction of the path and on the elevation.

*Left:* the part of an O wave that leaves the sea as X. To the north, along the magnetic meridian, nearly all of it does up to 20 degrees, and nearly nothing above 40. To the east little does,
except at grazing angles.

*Right:* what arrives, by its group path; the higher the mark, the less is lost at the ground. To the north the low rays, at 21 degrees, come as O+X and X+O, and
O+O and X+X are 10 dB weaker. The high rays, at 29 degrees, are the other way round. To the east the waves stay what they were.

![O on one hop, X on the next](../_static/figures/mixed_o_and_x_hops.png)

It prints:

```{literalinclude} output/mixed_o_and_x_hops.txt
:language: none
```

To the north O+X and X+O take the same time, as they are the same path from its two ends.

**Limits.** This part is experimental. The sea is smooth. Only the loss at the ground is shown: not absorption, focusing or antennas.

## The script

```{literalinclude} ../../examples/mixed_o_and_x_hops.py
:language: python
:lines: 3-
```
