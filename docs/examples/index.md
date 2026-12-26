# Examples

Short scripts in the folder `examples/`. Each makes its own ionosphere from formulas, prints a few numbers and stores one figure. None takes longer than
about 30 seconds. They need the extra `plots`. `model_ionosphere` also needs `models` and `msis`, and
`rays_over_the_earth` needs `plots3d`.

```bash
python examples/rays_in_a_plane.py
```

The figures and numbers on these pages come from `make figures`, which runs the scripts. A test compares the numbers with a new run.

```{toctree}
:maxdepth: 1
:caption: Rays

one_dimension_height
rays_in_a_plane
skip_distance_in_2d
ox_rays_in_3d
rays_over_the_earth
several_hops
several_hops_in_3d
fan_of_hops_in_3d
beam_sweep_in_3d
homing_with_a_wave
```

```{toctree}
:maxdepth: 1
:caption: Soundings, absorption and structures

vertical_ionogram
oblique_ionogram_with_field
mixed_o_and_x_hops
absorption
sporadic_e
plasma_bubble
model_ionosphere
```
