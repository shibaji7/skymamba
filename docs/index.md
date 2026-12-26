# skymamba

HF radio propagation through a structured ionosphere: ray tracing, absorption, scintillation and full-wave solvers that share one description of the
ionosphere.

:::{warning}
**Alpha.** skymamba is research software, version 0.x. The solvers are checked against theory and against each other, **not yet against measurements**. Names
and numbers may still change. It is not on PyPI yet.
:::

![Rays at 14 MHz through a Chapman layer](_static/figures/rays_in_a_plane.png)

*Eleven rays at 14 MHz under a Chapman layer: [the example](examples/rays_in_a_plane.md).*

| You want to | Go to |
|---|---|
| install it and see a first result | [Install](user/install.md), [Quick start](user/quickstart.md) |
| know the units, signs and the idea behind it | [One medium for every solver](user/concepts.md) |
| choose between rays and full wave | [Which solver](user/choosing.md) |
| use your own density, a model file or IRI | [Your own ionosphere](user/ionosphere.md), [Model files and IRI](user/models.md) |
| know how far to trust a number | [Accuracy and known limits](user/limits.md), [How the results are checked](user/checks.md) |
| read the equations | [Theory](theory/index.md) |
| see code with figures | [Examples](examples/index.md) |
| look up a function | [Reference](api/index.md) |

```{toctree}
:hidden:
:maxdepth: 1
:caption: Start here

user/install
user/quickstart
user/concepts
```

```{toctree}
:hidden:
:maxdepth: 1
:caption: Guide

user/choosing
user/ionosphere
user/models
user/parameters
user/limits
user/checks
user/pharlap
user/citing
```

```{toctree}
:hidden:
:maxdepth: 2
:caption: Examples

examples/index
```

```{toctree}
:hidden:
:maxdepth: 1
:caption: Theory

theory/index
```

```{toctree}
:hidden:
:maxdepth: 2
:caption: Reference

api/index
```

```{toctree}
:hidden:
:maxdepth: 1
:caption: Project

roadmap
changelog
dev/decisions/index
dev/release
```
