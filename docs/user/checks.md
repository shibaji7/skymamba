# How the results are checked

**No result has been compared with measurements yet.** What is checked is that the equations are solved correctly. Whether the ionosphere that you put in is the
right one, these tests cannot say. [Accuracy and known limits](limits.md) lists what is left out.

An expected value in a test comes from one of three places:

- a closed form or an integral that is worked out in another way, such as the parabolic and the quasi-parabolic layer,
- a law that holds for any ionosphere, such as reciprocity or the conservation of power,
- another method, such as a general integrator, or a second solver of this package that shares no code with the first.

A number that the tested code itself has printed is not an expected value.

![Rays under a quasi-parabolic layer, and their ranges against the closed form](../_static/figures/skip_distance_in_2d.png)

One such check as a picture, from the example [Skip distance, low and high rays](../examples/skip_distance_in_2d.md).

## How to read the tables

"Largest difference" is the largest one over all cases of that test, not a typical one. It was read from a run of the tests. It holds for the layers and the settings in
the test, and some tests ask for steps, cells or tolerances other than the defaults. A test allows more than the difference that was found, so numbers on your machine can be somewhat larger. The
differences in the tables say how well the equations are solved, not how well a real ray path is known. Tests marked `slow`
outside `tests/functional` are not in the tables.

The files are in `tests/physics/` where no other folder is given.

## Refractive index and magnetic field

| Part | Checked against | Largest difference | Test file |
|---|---|---|---|
| Appleton-Hartree index, O and X | Dielectric tensor, 6000 random sets of $X$, $Y$, $Z$ and angle | 3e-11 of $n^2$ | `test_dispersion_appleton_hartree.py` |
| Sen-Wyller index | Tensor averaged over the energies of the electrons by quadrature | 8e-14 of its value | `test_dispersion_sen_wyller.py` |
| IGRF field | Values from the calculator of the British Geological Survey, rounded to 1 nT | 0.45 nT | `ionosphere/test_magnetic_field.py` |

## Rays

| Solver | Checked against | Largest difference | Test file |
|---|---|---|---|
| `raytrace.vertical` | Virtual height of a parabolic layer in closed form | 2e-9 km | `test_vertical.py` |
| `raytrace.vertical` | Two overlapping layers, integral in high precision | 5e-8 km | `test_vertical.py` |
| `trace_plane` | Integrals of Bouguer's rule: ground range, group path and phase path | 9e-5 km | `test_ray2d.py` |
| `trace_plane` | Quasi-parabolic layer in closed form | 6e-4 km | `test_ray2d.py` |
| `trace_plane` | `ray3d.trace`, level layers and gradients in the plane | 3e-6 km | `test_ray2d.py` |
| `ray3d.trace` | Quasi-parabolic layer in closed form | 2e-4 km | `test_ray3d_layers.py` |
| `ray3d.trace` | Density that changes in all directions; another integrator, in latitude and longitude | 3e-8 km | `test_ray3d_gradients.py` |
| `ray3d.trace` | The same ray sent back from where it landed | 3e-7 km | `test_ray3d_gradients.py` |
| `magnetoionic.trace` | Vertical O and X: height and group path from the sounding integral | 3e-5 km | `test_magnetoionic.py` |
| `magnetoionic.trace` | Another integrator, with derivatives of the Appleton-Hartree index by differences | 7e-7 km | `test_magnetoionic.py` |
| `magnetoionic.trace` | No field: the rays of `ray3d.trace` | 2e-5 km | `test_magnetoionic.py` |
| `home` | Launch angles of low and high rays in closed form | 6e-5 degrees | `test_homing.py` |
| `skip_distance` | Closed form | 0.0024 km | `sounding/test_landing.py` |
| `muf` | Closed form | 2.3e-6 of the frequency | `sounding/test_landing.py` |
| `muf`, X wave | Field across the path: integral of Bouguer's rule | 1.6e-6 of the frequency | `sounding/test_with_field.py` |
| `oblique_ionogram`, X wave, two hops | Field across the path: integral of Bouguer's rule | 2e-4 km of range | `sounding/test_with_field.py` |
| `oblique_ionogram`, `mode="both"`, O and X on two hops | Field across the path: the integrals of both waves add up to the distance | 0.05 km of range | `sounding/test_with_field.py` |
| `muf`, O and X waves, sporadic E | Field across the path: integral of Bouguer's rule through the thin layer | 3.4e-6 of the frequency | `sounding/test_with_field_and_es.py` |
| `skip_distance`, X wave | Field across the path: integral of Bouguer's rule | 5e-5 km | `sounding/test_with_field.py` |
| `muf`, O wave | Field across the path: the MUF without a field | 6e-12 of the frequency | `sounding/test_with_field.py` |
| `trace_focused` | Area of a ray tube in a quasi-parabolic layer, closed form | 5e-5 of the area | `test_focusing.py` |
| `doppler_shift_hz` | Layer that rises at a constant speed, vertical echo | 3e-9 of the shift | `test_doppler.py` |
| `doppler_shift_hz` | Difference of the phase paths of two moments, fixed ends | 1.2e-5 of the shift | `test_doppler.py` |

## Absorption

| Solver | Checked against | Largest difference | Test file |
|---|---|---|---|
| `vertical_absorption` | Linear layer in closed form, with collisions | 7e-11 of the loss | `test_absorption_vertical.py` |
| `vertical_absorption` | Loss of the echo from the wave equation, without a field | 0.17 % | `test_absorption_turning.py` |
| `vertical_absorption` | Loss of the O and the X echo from `layers1d`, field at an angle | 0.04 % | `test_absorption_turning.py` |
| `vertical_excess_phase` | Exponential D region with collisions, isotropic, O and X, closed form | 2.4e-7 of the phase | `test_absorption_phase.py` |
| `compare_methods` | Uniform column; index from the dielectric tensor, Sen-Wyller by quadrature | within 2e-6 | `test_absorption_methods.py` |
| `absorption_along_ray` | Vertical integral of the same echo | 2e-6 of the loss | `test_absorption_along_ray.py` |
| `absorption_along_ray` | Phase integral to the complex turning point, 30° to 90° elevation | 0.01 % at $Z = 0.01$, 0.94 % at $Z = 0.1$ | `test_absorption_turning.py` |
| `absorption_along_ray`, O and X rays | Change of the phase path between fixed ends in a changed medium, dipole field | 5e-6 of the loss | `test_absorption_magnetoionic.py` |
| `absorption_along_ray`, O and X rays | Field across the path: phase integral to the complex turning point | O 0.01 %, X 0.15 % at $Z = 0.01$ | `test_absorption_magnetoionic.py` |
| `absorption_along_ray`, O and X rays | Oblique echoes from `layers1d`, field at an angle | 0.1 % | `test_absorption_magnetoionic.py` |
| Leak of oblique O rays into the Z mode | Echoes from `layers1d` | 0.006 of the power | `test_absorption_magnetoionic.py` |

The 0.17 % is for a layer only 5 to 10 wavelengths thick. That is the error of the ray picture, not of the integral. In the phase integrals the error grows as $Z^2$, because
the ray is the one without collisions.

## Full wave

Differences are in the amplitude for an incident wave of amplitude 1, unless a row says otherwise.

| Solver | Checked against | Largest difference | Test file |
|---|---|---|---|
| `layers1d` | Slab with sharp faces, any incidence, closed form | 4e-15 | `test_fullwave_layers1d.py` |
| `layers1d` | Slab in an oblique magnetic field, closed form | 3e-14 | `test_fullwave_layers1d.py` |
| `layers1d` | Linear layer, Airy functions | 3e-11 | `test_fullwave_layers1d.py` |
| `phase_screen` | Gaussian beam in free space, closed form | 9e-12 | `test_fullwave_phase_screen.py` |

## Scintillation

| Solver | Checked against | Largest difference | Test file |
|---|---|---|---|
| `propagate_cut` | Weak sinusoid in a layer, first order in closed form | 0.24 % of the intensity change | `scintillation/test_propagation.py` |
| `weak_scatter_s4_power_law` | Integral over the spectrum | 1.2e-9 of S4 | `scintillation/test_weak.py` |

Statistical tests, such as S4 of an ensemble of random screens against weak-scatter theory, compare a mean with its standard error. The means are within 3.5 standard errors.

## Several parts together

The tests in `tests/functional/` go through several modules at once, as a user does.

| What is done | Law or closed form | Largest difference | Test file |
|---|---|---|---|
| Ray straight up in two and three dimensions, without a field, O and X, against the ionogram | Both are the same echo | 3.5e-6 km of virtual height | `test_dimensions.py` |
| One layer as a formula, a profile, a slice and a grid, each through both tracers | Quasi-parabolic closed form | formula 3e-4 km, tables with 1 km levels 0.07 km | `test_dimensions.py` |
| O and X rays in a field that becomes weaker | Splitting falls as $B$, mean shift as $B^2$ | 0.65 % of the ratios 2 and 4 | `test_dimensions.py` |
| `oblique_ionogram` for O and X, and `home` | The same rays through a wave across the path in a dipole field | 0.007 km of group path | `sounding/test_with_field.py` |
| `skip_distance` for O and X, and `home` | Two rays just beyond it, none before it, through a wave in a dipole field | both sides within 0.2 % of the distance | `sounding/test_with_field.py` |
| `oblique_ionogram` for O and X, and `home`, through level, tilted and rippled sporadic E | The same rays, up to nine by way of the thin layer | 0.002 degrees, 0.02 km of group path | `sounding/test_with_field_and_es.py` |
| `oblique_ionogram` for O and X, two and three hops, there and back | Reciprocity, through a wave across the path in a dipole field | 0.012 km of group path | `sounding/test_with_field.py` |
| `oblique_ionogram` for O and X, two and three hops | Copies of one hop, under a level layer with an upright field | 4e-6 km of group path, 3e-10 of the absorption | `sounding/test_with_field.py` |
| Polarisation of O and X in thin plasma | Equation of motion of an electron | 1e-10 | `physics/test_ground.py` |
| `ground.reflected_share` | O and X together carry what Fresnel's coefficients reflect | 1e-9 of it | `physics/test_ground.py` |
| `ground.reflected_share` | Reciprocity: the way back in the opposite magnetic field, over ground with losses | 1e-9 of it | `physics/test_ground.py` |
| `muf` for O and X, there and back | Reciprocity, in the same medium | 6e-7 of the frequency | `sounding/test_with_field.py` |
| `muf` in the plane, `home` in space | A ray exists just below the MUF, none above | both sides within 1e-4 of the frequency | `test_dimensions.py` |
| Three hops without a field, O and X, layer that changes with latitude | Angular momentum about the axis is kept | 1.1e-9 of its value | `test_laws.py` |
| Link through a travelling wave in a magnetic field, there and back | Reciprocity | 5e-5 km of phase or group path | `test_laws.py` |
| Doppler shift of a link over one period of a wave | Its integral is the change of the phase path | 1.5e-4 km of a 4.5 km swing | `test_laws.py` |
| O and X phase paths at 100, 200 and 400 MHz | Faraday rotation, first order in $1/f^2$ | 0.31 %, 0.08 %, 0.02 % | `test_laws.py` |
| Parameter file, layer, rays, absorption, figure | Quasi-parabolic closed forms | 3e-5 km, 1e-7 of the loss | `test_whole_flow.py` |

Two of these numbers matter in practice. A layer in a **table** has the error of the table: rays through a layer with a sharp lower edge land up to 0.07 km off with
1 km levels, about four times less with levels half as far apart, and far more with coarse levels. The difference in the Faraday row is the
known error of the first-order formula, which falls as $1/f^2$. It is not an error of the rays.

## Run the tests

```bash
python -m pytest                       # all of them
python -m pytest -m "not slow"         # a shorter run
python -m pytest tests/functional      # several parts together
```
