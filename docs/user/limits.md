# Accuracy and known limits

**Nothing here has been compared with measurements yet.** The solvers are checked against closed forms, limits, conservation laws, published
values and each other. The tests are in the folder `tests/`. That shows that the equations are solved well. It does not show that your
ionosphere is right.

The limits below are those that the parts state themselves. Each links to the page with the details.

## Everywhere

- The Earth is a sphere of 6371 km. On an ellipsoid the same ranges differ by up to 0.6 %, most on north-south paths near the equator.
- The ground is a smooth sphere. Ground losses are not computed.
- Field strength comes from `raytrace.focusing`, for one ray at a time and not near caustics. There is no link budget, antenna or noise.

## Rays ([plane and vertical](../api/raytrace2d.md), [three dimensions](../api/raytrace3d.md), [O and X](../api/raytrace_magnetoionic.md))

- The ionosphere stands still while a ray is on its way.
- A layer or a wall that the medium does not declare can be stepped over if it is much thinner than a step. Steps are at most 5 km long and
  1 km high by default.
- Rays in a plane ignore the density gradient across the plane. They estimate the push it would give.
- Collisions do not bend the rays.
- O and X rays need a frequency above the gyrofrequency for X. A ray that runs exactly into X = 1 along the field ends as `FAILED`.
- Homing finds rays of one hop. Rays far outside the great circle, landing points that swing back and forth within one step of the first
  fan, and high rays very close to penetration can be missed, and nothing says so. Take a finer fan for strong structure.
- Doppler shift is computed between fixed ends. For O and X rays the magnetic field is taken as constant in time.
- Vertical sounding ignores collisions, also in the delay.

## Soundings ([reference](../api/sounding.md))

- Oblique ionograms, MUF, skip distance and coverage leave out the magnetic field unless you ask for a wave with `mode="O"` or `mode="X"`. That part is experimental, with
  X only above the gyrofrequency. `muf_estimate` always leaves the field out. MUF is for one hop.
- Several hops of `mode="O"` or `mode="X"` are the same wave on every hop, and nothing warns that the ground turns a part of each into the other: over the sea nearly
  all of it for rays below some 20 degrees along the magnetic meridian ([table](../theory/rays.md#several-hops)). `mode="both"` gives those mixed paths too. All that is
  reflected is taken to be so by one kind of smooth ground: a path from land to sea needs `ground_loss_db` for each. Rays that arrive together are given one by one, without their interference.
- Without a `mode`, rays of several hops are found from rays of the first hop. Under a wave or a tilt the high ray can be missed; a warning says how many
  were given up. With a `mode` they are looked for by where the last hop lands.
- With `mode`, rays are looked for that start close to the great circle. Where a strong gradient sends a ray far to the side, or for a ray that has to
  start away from the receiver, use `oblique_ionogram(..., tracer="3d")`.
- O and X through sporadic E: under level, tilted, patchy and gently rippled layers the rays and the MUF were those of `home`. Where strong ripples (1 km high,
  40 km long) lie at an angle to the path, neither search finds every ray, and both say so with a warning: join the results of `tracer="plane"` and
  `tracer="3d"`. Times are longer there: up to six minutes for one frequency, and up to five for a MUF, on a busy computer.
- Several hops of O and X under sporadic E: with strong ripples there are dozens of rays (63 for two hops over 800 km at 7 MHz), and one frequency took eight
  minutes on a busy computer. Where a tilted layer ends, the same elevation can come down in two ways, one reflected by the layer and one past it, and only one is
  followed: in one of our cases a ray was found from one end of the path and not from the other, without a warning. Try both ends if it matters.
- Rays that leave lower than 1 degree are not counted (`sounding.min_elevation_deg`), nor high rays that need an aim finer than
  `sounding.finest_step_deg`.
- Through a travelling wave with a tilted sporadic-E layer an oblique ionogram takes one or two minutes, and so does a MUF.

## Absorption ([reference](../api/absorption.md))

- For the loss of the O or X wave along a ray, trace the ray as that wave (`raytrace.magnetoionic`). O and X on a ray traced without the field
  neglect that the two waves take other paths. Near the top of the ray the deviative part is then that of a wrong height.
- In layers of 2 or 3 km scale at 3 MHz, a part of O becomes X, and of X becomes O. The loss along the ray does not have it: up to 0.12 dB in our
  tests, without a warning.
- At turning points the loss is right to first order in the collisions. That is not good where ν/ω is near 1 or more and X is above 0.2 at the same
  place.
- In layers of a few wavelengths, and near the critical frequency, a part of the wave tunnels through. The ray picture then has an
  error, and nothing warns of it.
- Where the field is steep, part of the O wave leaks into the Z mode. You get a warning, and NaN where the leak is large.
- In the D region use `model="sen_wyller"`. Appleton-Hartree gives too much absorption there: at 70 km and 3 MHz 10 % for O and 20 % for X in
  the case tabulated on the [physics page](../api/physics.md).
- The laboratory cross section of air has a part that does not grow with the speed of the electron. Sen and Wyller assume that there is none.
- Excess phase is for waves that go through. A wave reflected below `top_km` gets NaN.

## Full wave ([reference](../api/fullwave.md))

- Layered solver: a level layer, one plane wave. The profile is linear between your heights, so sample a smooth layer finely.
- Phase screens: forward waves only, small angles, one component of the field, no magnetic field, no collisions.
- Both work on a flat piece without the ground.

## Scintillation ([reference](../api/scintillation.md))

- Two dimensions, and a plane wave that travels vertically. A satellite not much higher than the layer sends a wave that is curved there.
- The plane should lie across the magnetic field. In a plane along the field the scattering out of the plane is missed.
- Time series assume that the pattern moves without changing.
- Strong focusing inside the layer makes the method wrong. A warning is given.

## Ionosphere ([reference](../api/ionosphere.md), [structures](../api/structures.md))

- `DipoleField` is off from the IGRF by 15 % in strength on average, and by up to 80 % in the South Atlantic at 300 km (90 % at the
  ground). Use `IgrfField` for real work.
- `IgrfField` is IGRF-14, for 1900 to 2030. After 2025 it is a forecast.
- IRI gives medians, without sporadic E.
- GITM files start near 100 km and WAM-IPE at 90 km. Most of the absorption in daytime happens below.
- Structures are shapes. Bubbles and irregularities follow a dipole and are for low magnetic latitudes.
- Many defaults of the structures are assumptions. Their status and source are in the [parameters](parameters.md).

## What it warns of

`AccuracyWarning` says that a result was returned and is doubtful. `ValidityWarning` says that the input is outside the range where the method
holds. To stop at the first one:

```python
import warnings

from skymamba.errors import PropagationWarning

warnings.simplefilter("error", PropagationWarning)
```
