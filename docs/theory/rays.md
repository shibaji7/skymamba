# Rays

These are the equations as the code has them. Names in brackets after a heading are the modules. The sources are those that the modules cite; where a module cites
none, none is given.

## Signs, units and symbols

A wave varies as $\exp(i\omega t - i k n\,\hat{\mathbf t}\cdot\mathbf r)$. An absorbed wave then has a refractive index $n$ with a **negative** imaginary part. Lengths of
paths are in km, everything else is in SI units.

| Symbol | Meaning | In the code |
|---|---|---|
| $f$, $\omega = 2\pi f$, $k = \omega/c$ | wave frequency, angular frequency, wave number in vacuum | `freq_hz` |
| $N$, $f_p$ | electron density, plasma frequency: $f_p^2 = N e^2 / (4\pi^2 \varepsilon_0 m)$ | `ne_m3`, `units.plasma_frequency_hz` |
| $\mathbf B$, $f_B$ | magnetic field (east, north, up), gyrofrequency: $f_B = e B / (2\pi m)$, positive | `b_t`, `units.gyrofrequency_hz` |
| $\nu$ | collision frequency for momentum transfer | `nu_hz` |
| $X = (f_p/f)^2$, $Y = f_B/f$, $Z = \nu/\omega$ | the three ratios that decide everything | |
| $\theta$ | angle between wave normal and field | `theta_deg` |
| $\hat{\mathbf t}$, $\mathbf p = n\,\hat{\mathbf t}$ | wave normal, and the "momentum" of a ray | `RayPath.direction` is $\hat{\mathbf t}$ |
| $R$, $r$ | radius of the Earth, 6371 km, and distance from its centre | `constants.RE_KM` |

## Refractive index of a cold plasma

[`physics.appleton_hartree`](../api/physics.md). With $U = 1 - iZ$ and $W = U - X$,

$$
n^2 = 1 - \frac{X W}{U W - \tfrac12 Y^2 \sin^2\theta \pm S}, \qquad
S = \sqrt{\tfrac14 Y^4 \sin^4\theta + Y^2 \cos^2\theta\, W^2}
$$

(Ratcliffe 1959; Budden 1985, chapter 4). This is the Appleton-Hartree equation. The code solves equal forms that lose no digits near a reflection.

**O and X.** For $X < 1$ the upper sign is O and the lower one X. O has $n^2 = 1 - X/U$ across the field, as if there were none. For larger $X$ a label follows the same
wave continuously in $X$. Without a field both are the isotropic wave, $n^2 = 1 - X/U$.

**Where a wave going straight up turns** (no collisions, [`raytrace.vertical`](../api/raytrace2d.md)):

| Wave | Turns at | Cutoff frequency |
|---|---|---|
| isotropic, O | $X = 1$ | $f_p$ |
| X, above the gyrofrequency | $X = 1 - Y$ | $\sqrt{f_p^2 + f_B^2/4} + f_B/2$ |
| X, below the gyrofrequency | $X = 1 + Y$ | $\sqrt{f_p^2 + f_B^2/4} - f_B/2$ |

The exceptions, such as a field that is exactly vertical, are in the module.

## Refractive index in air

[`physics.sen_wyller`](../api/physics.md). In air the collision rate of an electron grows with its energy, as $\nu_m u$ for the energy $u k_B T$. The plasma then responds as
a cold one does, with $1/(q - iZ)$ replaced by its mean over the energies,

$$
a(q) = \frac{1}{\Gamma(5/2)} \int_0^\infty \frac{u^{3/2} e^{-u}}{q - i Z_m u}\, du, \qquad Z_m = \nu_m/\omega,
$$

where $q$ is $1 + Y$, $1 - Y$ and 1 for the three components (Sen and Wyller 1960). For $\nu_m$ much smaller than $|\omega \pm \omega_B|$ this is the Appleton-Hartree
equation with $\nu = \tfrac52 \nu_m$.

A medium always holds $\nu$. With `model="sen_wyller"` the absorption functions take $\nu_m = \tfrac25 \nu$ themselves.

## Rays

[`raytrace.ray3d`](../api/raytrace3d.md), [`raytrace.ray2d`](../api/raytrace2d.md). Rays follow Hamilton's equations (Haselgrove 1955; Budden 1985, chapter 14). Without a magnetic
field and without collisions $H = \tfrac12 (p^2 - n^2)$ with $n^2 = 1 - X$, and $H = 0$ on a ray. The variable is the group path $\tau$, the speed of light times the
travel time of a pulse:

$$
\frac{d\mathbf r}{d\tau} = \mathbf p, \qquad \frac{d\mathbf p}{d\tau} = -\tfrac12 \nabla X .
$$

`ray3d` solves this in axes fixed to the centre of the Earth, so the Earth is round without a further term. Nothing is divided by $n$, so a ray that turns at $n = 0$ needs no special
care.

`ray2d` has the same equations in the plane of a great circle, with the angle $\varphi$ along it:

$$
\frac{dr}{d\tau} = p_r, \qquad \frac{d\varphi}{d\tau} = \frac{L}{r^2}, \qquad
\frac{dp_r}{d\tau} = \frac{L^2}{r^3} - \tfrac12 \frac{\partial X}{\partial r}, \qquad
\frac{dL}{d\tau} = -\tfrac12 \frac{\partial X}{\partial \varphi} .
$$

It leaves out the gradient across the plane, and estimates the sideways push that this gradient would give.

## Bouguer's law

In the last equation $L = r\, n \cos(\text{elevation})$. Where the density depends on height only, the right side is zero, and

$$
r\, n \cos(\text{elevation}) = R \cos(\text{elevation at the ground})
$$

all along the ray. This is Snell's law on a sphere. A ray turns where $r n$ has fallen to this constant, not where $n = 0$. The solvers do not use the law; the [tests](../user/checks.md) do.

With a magnetic field the whole of $\mathbf r \times \mathbf p$ is no longer constant. What is left is its component along an axis about which density and field are symmetric.

## O and X rays

[`raytrace.magnetoionic`](../api/raytrace_magnetoionic.md). Let $\mathbf Y$ be the vector of length $Y$ along the field, and

$$
b = (\mathbf p\cdot\mathbf Y)^2, \qquad M = \tfrac12\left(Y^2 + b + \sqrt{(Y^2 - b)^2 + 4 b (1 - X)}\right) .
$$

The two waves have

$$
H_O = \tfrac12\left(p^2 - 1 + X - \frac{X b}{M}\right), \qquad
H_X = \tfrac12\left((1 - X - Y^2)(p^2 - 1 + X) + X M\right) .
$$

Each is zero exactly where the Appleton-Hartree equation without collisions holds, and is regular at reflection. The one singular point is $X = 1$ with the wave normal along the field, where the O wave meets the Z mode.
With subscripts for derivatives the rays are

$$
\frac{d\mathbf r}{d\tau} = \frac{H_{\mathbf p}}{T}, \qquad \frac{d\mathbf p}{d\tau} = -\frac{H_{\mathbf r}}{T}, \qquad
T = \mathbf p\cdot H_{\mathbf p} + 2 X H_X + \mathbf Y\cdot H_{\mathbf Y} .
$$

$H_X$ in $T$ is the derivative with respect to $X$, not the function of the X wave. $T$ makes $\tau$ the group path again. $H_{\mathbf r}$ includes the gradient of the magnetic field.

The ray $d\mathbf r/d\tau$ and the wave normal $\mathbf p$ have different directions. The angle $\alpha$ between them is in `meta["ray_normal_angle_deg"]`. See
[the example](../examples/ox_rays_in_3d.md).

## The three lengths of a ray

| | Definition | Without a field | In `RayPath` |
|---|---|---|---|
| group path | $P' = \int d\tau$ | $\int ds/n$ | `group_path_km` |
| phase path | $P = \int \mathbf p\cdot d\mathbf r = \int n \cos\alpha\, ds$ | $\int n^2\, d\tau$ | `phase_path_km` |
| length | $S = \int \lvert d\mathbf r \rvert$ | $\int n\, d\tau$ | `ray_length_km` |

Without a field $P \le S \le P'$, and they are equal in free space.

For a wave that goes straight up, `raytrace.vertical` integrates over height instead (Budden 1985, chapter 13; Davies 1990, chapter 5). The virtual height is half the group path of the echo,

$$
h'(f) = \int_0^{h_r} n'\, dh, \qquad n' = n + f\, \frac{\partial n}{\partial f} ,
$$

with $n'$ from the exact derivative of the Appleton-Hartree equation (`appleton_hartree.group_index`).

## Several hops

[`raytrace.multihop`](../api/raytrace2d.md). The ground is a smooth sphere. The next hop leaves with the azimuth of arrival, and with an elevation equal to the angle of arrival.

**O and X at the ground.** What comes down as an O wave leaves the ground as a sum of O and X. The ground reverses the direction of travel up and down, and so the
sense in which the field of the wave turns about its way. Whether a wave is O or X depends on that sense and on whether it goes along the magnetic field
or against it. A steep wave changes both and stays what it was. A low wave along the magnetic meridian changes only the first, and leaves the ground
as the other wave. From the polarisation of the two waves where the plasma begins (Appleton-Hartree with X towards zero) and the Fresnel coefficients of sea water, for a
field with a dip of 65 degrees and a gyrofrequency of 1.3 MHz, the share of the power of an O wave that leaves the ground as X is

| Elevation | Along the meridian, 5 and 15 MHz | Across it, 5 and 15 MHz |
|---|---|---|
| 5° | 0.96, 0.99 | 0.4 to 0.5, 0.1 to 0.2 |
| 15° | 0.88, 0.99 | 0.12 to 0.15, 0.01 to 0.03 |
| 30° | 0.2, 0.05 | 0.04, 0.01 |
| 60° | 0.01, below 0.005 | below 0.005 |

Other grounds reflect the level and the upright part of the field less alike, and the shares differ: over very dry ground an O wave at 5 degrees stays O along the
meridian, and mostly becomes X across it at 15 MHz.

[`physics.ground.reflected_share`](../api/physics.md) gives the shares, and `raytrace.multihop.ground_loss_db` the loss along a path,

$$
L = -10 \log_{10} \prod_i \left| \mathbf{e}_{i+1}^{*} \cdot \mathsf{R}_i\, \mathbf{e}_i \right|^2 ,
$$

with $\mathbf{e}_i$ the field of the wave of hop $i$, of length 1, and $\mathsf{R}_i$ the reflection. The two fields of one direction are orthogonal, so the powers of O and X add up to what
the ground does not take. A path of $n$ hops becomes $2^n$ rays. A wave is taken to keep its polarisation below `ground.limiting_height_km`, 90 km. Only the
direction of the magnetic field at that height counts. Between 70 and 120 km the loss of two hops in a dipole field over wet ground changed by 0.1 dB in the median of 16 directions,
but by up to 1.3 dB at an elevation of 8 degrees, and by 5 dB for one ray there that loses 10 dB.

## Absorption along a ray

[`absorption`](../api/absorption.md). The loss in decibels, one way, along a ray traced without the field, is

$$
A = 8.686\, \frac{\omega}{c} \int |\operatorname{Im} n|\, n_0\, dP' ,
$$

where $n$ is the index of the wanted wave with collisions, and $n_0 = \sqrt{1 - X}$ is that of the ray, so that $n_0\, dP'$ is the length of a piece of the ray.

Near a turning point this is too small, since the wave with collisions turns at a complex height. There the first order in the collisions is used,

$$
A_1 = 8.686\, \frac{\omega}{2c} \int |\operatorname{Im} n^2|\, \frac{n_0}{n_m}\, dP' ,
$$

with $n_m$ the index of the wanted wave without collisions. The two are mixed smoothly between two values of $n_0^2$, `ray_absorption.turning_n2_low` and `turning_n2_high`.

If $\nu$ is constant and there is no field, $A_1$ has a simple form for every layer and every ray:

$$
A_1 = 8.686\, \frac{\nu}{2 c\, (1 + Z^2)}\, (P' - P) .
$$

Rays of the O and X waves have the loss of their own wave. The energy does not move along the wave normal, and the phase path $P$ takes the place of the length:

$$
A = 8.686\, \frac{\omega}{c} \int \frac{|\operatorname{Im} n|}{n_m}\, dP , \qquad
A_1 = 8.686\, \frac{\omega}{2 c} \int \frac{|\operatorname{Im} n^2|}{n_m^2}\, dP .
$$

The two are mixed in the same way, with $n_m^2$ in the place of $n_0^2$.

## Focusing

[`raytrace.focusing`](../api/raytrace_focusing.md). The power radiated into a small solid angle stays between the rays around it. If these span the area $A$ of the wave front for each unit of solid angle at
the start, a transmitter of power $P_t$ and gain $G$ gives the power density $S$ and the peak field

$$
S = \frac{P_t\, G}{4\pi\, |A|}, \qquad |E| = \sqrt{2 Z_0 S / n}, \qquad Z_0 = \mu_0 c .
$$

In free space $A$ is the square of the distance. The code finds $A$ from close neighbours that it traces around each ray. Where neighbouring rays cross, $A = 0$: this is a caustic, for example at the
[skip distance](../examples/skip_distance_in_2d.md). Rays do not give the field there, and the result is NaN. Beyond a caustic the phase of the wave is a quarter of a turn ahead,

$$
\phi = \tfrac{\pi}{2}\, m - k P
$$

after $m$ caustics.

## Doppler shift

[`raytrace.doppler`](../api/raytrace3d.md). Between two fixed places the phase path changes, to first order, only through the medium and not through the shift of the ray (Fermat's principle; Bennett 1967).
So one ray is enough:

$$
\frac{dP}{dt} = -\int \frac{H_X}{T}\, \frac{\partial X}{\partial t}\, d\tau, \qquad \Delta f = -\frac{f}{c}\, \frac{dP}{dt} .
$$

Without a field $H_X/T = \tfrac12$. The shift is positive when the phase path becomes shorter, as under a layer that comes down. For O and X rays the magnetic field is taken as constant in time.

## Sources

As the modules cite them:

- Bennett 1967, J. Atmos. Terr. Phys. 29, 887-891
- Budden 1985, *The Propagation of Radio Waves*, chapters 4, 13 and 14
- Davies 1990, *Ionospheric Radio*, chapter 5
- Haselgrove 1955
- Ratcliffe 1959, *The Magneto-Ionic Theory*
- Sen and Wyller 1960, J. Geophys. Res. 65, 3931
