# Full-wave solvers

This page gives the equations that the solvers in `skymamba.fullwave` solve, in the form in which the code holds them. It names the module of
each. The [reference](../api/fullwave.md) lists every function and the
measured accuracy.

| Solver | Unknown | Medium | Module |
|---|---|---|---|
| Level layers | reflection and transmission of a plane wave | varies with height, any magnetic field | `layers1d` |
| Phase screens | field going up | varies in a vertical plane, no magnetic field, no collisions | `phase_screen` |

## Conventions

- Fields at one frequency are complex and vary as $\exp(+i\omega t)$. A wave that goes up is $\exp(i\omega t - ikz)$, and loss gives the
  permittivity a **negative** imaginary part.
- $z$ is up. $x$ is horizontal in the plane of the wave, and $y$ is horizontal, 90 degrees to the left of $x$. With $x$ to the east, $y$ is
  north.
- The solvers take lengths in **metres** (`_m`), a `Medium` and the figures use kilometres (`_km`). Densities are in m⁻³, frequencies in Hz,
  collision frequencies in s⁻¹, magnetic fields in T.
- Magnetic fields of waves are carried as $\mathbf h = Z_0 \mathbf H$, in V/m like $\mathbf E$. $k = \omega/c$ is the wavenumber of free space.
- **Perpendicular** amplitudes are $E_y$, across the plane of incidence. **Parallel** amplitudes are $Z_0 H_y$. A parallel wave that goes
  down therefore has $E_x$ of the opposite sign to its amplitude, and at vertical incidence the two reflection coefficients of an isotropic
  layer are equal and opposite. These are the definitions of Budden (1985, *The Propagation of Radio Waves*).
- $X = (f_p/f)^2$, $Y = eB/(m\omega)$ as a vector along the magnetic field, $U = 1 - i\nu/\omega$.

## Maxwell's equations and the electrons

The solver for level layers starts from

$$
\nabla\times\mathbf E = -\mu_0\,\frac{\partial\mathbf H}{\partial t}, \qquad
\nabla\times\mathbf H = \varepsilon_0\,\frac{\partial\mathbf E}{\partial t} + \mathbf J, \qquad
\frac{\partial\mathbf J}{\partial t} = \varepsilon_0\omega_p^2\,\mathbf E - \frac{e}{m}\,\mathbf J\times\mathbf B - \nu\,\mathbf J .
$$

The last one is the equation of motion of cold electrons, $m\,d\mathbf v/dt = -e(\mathbf E + \mathbf v\times\mathbf B) - m\nu\mathbf v$, with
$\mathbf J = -eN\mathbf v$. $\mathbf B$ is the steady magnetic field. The collision frequency $\nu$ is the one for momentum transfer and does
not depend on the speed of the electron. Ions, pressure and all nonlinear terms are left out.

At one frequency this gives $\mathbf D = \varepsilon_0\,\boldsymbol\varepsilon\,\mathbf E$ (`_plasma`) with

$$
\boldsymbol\varepsilon = 1 - X\,\mathbf M^{-1}, \qquad
\mathbf M\mathbf v = U\mathbf v - i\,\mathbf v\times\mathbf Y, \qquad
\mathbf M^{-1} = \frac{U^2 + iU\mathbf K - \mathbf Y\mathbf Y^{T}}{U\,(U^2 - Y^2)}, \qquad \mathbf K\mathbf v = \mathbf v\times\mathbf Y .
$$

Without a magnetic field $\varepsilon = 1 - X/U$.

## Level layers

Modules `layers1d`, `_steps`, `_scattering`. The medium varies with $z$ alone, and all fields vary as $\exp(i\omega t - ikSx)$ with
$S = \sin(\text{angle of incidence})$. Four components are continuous, and obey (Clemmow and Heading 1954; Berreman 1972)

$$
E_x' = -ik\,(h_y + S E_z), \quad E_y' = ik\,h_x, \quad h_x' = ik\,(D_y - S^2E_y), \quad h_y' = -ik\,D_x ,
$$

with $\mathbf D = \boldsymbol\varepsilon\mathbf E$, and $E_z$ from $D_z = -S h_y$. The profile is taken as straight lines between the heights given; that is
the only approximation of it.

The system is solved with Magnus steps of fourth order (Iserles et al. 2000). Each step is halved until its estimated error is below `layers1d.step_tolerance`.
The steps are joined as **scattering matrices**, which hold only ratios of waves out to waves in (Redheffer's star product; Li 1996, J. Opt. Soc. Am. A 13,
1024). A layer through which almost nothing tunnels is therefore no harder than another.

The reflected wave is taken at the lowest height given and the transmitted wave at the highest, both relative to the incident wave at the lowest. Where
the vertical permittivity passes through zero, the equations are singular without collisions, and the solver refuses.

## Phase screens

Module `phase_screen`, after Knepp (1983, Proc. IEEE 71, 722), but without his parabolic approximation in free space. The field $E_y$ on a
level line is carried up. It is split into plane waves, and each keeps its exact vertical wavenumber in the mean refractive index $\bar n$:

$$
\hat E(\kappa, z + \Delta z) = \hat E(\kappa, z)\,\exp\!\left(-i\sqrt{k^2\bar n^2 - \kappa^2}\;\Delta z\right) .
$$

In the middle of each slab the field is multiplied by

$$
\exp\!\left(-ik\,(n - \bar n)\,\Delta z\right), \qquad n = \sqrt{1 - X} .
$$

For one thin screen of electrons with the column density $N$ the phase is, to first order, $+r_e\lambda N$ (`screen_phase_rad`): the phase is
advanced. Waves that are scattered back are left out, and so are the magnetic field and collisions. The solver warns when its
own estimates of the angles, of the reflected power or of the change of the index are too large.

## Sources

Named as in the code. Budden, Iserles, Knepp, Li and Redheffer's product are marked there as cited from memory.

- Berreman (1972) and Clemmow and Heading (1954), the four first-order equations of a level medium.
- Budden (1985), *The Propagation of Radio Waves*.
- Iserles et al. (2000), Acta Numerica, the Magnus method.
- Knepp (1983), Proc. IEEE 71, 722.
- Li (1996), J. Opt. Soc. Am. A 13, 1024, scattering matrices.
