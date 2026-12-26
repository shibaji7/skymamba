# From a model: IRI, MSIS, or a file

Rays and absorption at 14 MHz in the climatology of IRI, with collision rates from MSIS and the magnetic field of the IGRF. It needs the extras
`models` and `msis`. The low rays are turned by the E and F1 layers, below 150 km.

With the name of a SAMI3 file as argument, the same script uses that instead.

![From a model: IRI, MSIS, or a file](../_static/figures/model_ionosphere.png)

It prints:

```{literalinclude} output/model_ionosphere.txt
:language: none
```

**Limits.** IRI gives median conditions, not those of the day. The flux and Ap in the script are examples: look them up for your date. SAMI3 has little or nothing of
the D region, where much of the loss is. Files of SAMI3 are not part of skymamba. Set the start of the run and the time to those of your file.

## The script

```{literalinclude} ../../examples/model_ionosphere.py
:language: python
:lines: 3-
```
