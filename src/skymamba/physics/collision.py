# SPDX-License-Identifier: LGPL-3.0-or-later
# Copyright (C) 2026 Shibaji Chakraborty
"""Electron collision frequencies.

**Two different frequencies are in use, and mixing them up is a factor of 2.5 in absorption.**

``nu_en``, ``nu_ei``
    the momentum-transfer frequency averaged over a Maxwellian, as tabulated by Schunk and Nagy. It is the ``nu_hz`` of
    `skymamba.contracts.MediumState` and of `skymamba.physics.appleton_hartree`.
``nu_m``
    the mono-energetic frequency at the most probable speed sqrt(2kT/m): the ``nu_m_hz`` of `skymamba.physics.sen_wyller`. It fits gases,
    such as N2, whose collision rate is proportional to the electron's energy.

For such a gas nu_en = 5/2 nu_m. The same factor gives the frequency to use in the Appleton-Hartree equation when nu_m is much smaller than
abs(omega +- omega_B). In the opposite limit it is 3/2 nu_m, and in between no single frequency works: use the Sen-Wyller index there.
Appleton-Hartree with 5/2 nu_m then gives too much absorption. In thin plasma, with 5e-5 T at 20 degrees to the wave normal:

======  ============  ==============  ==============  ===============
Height  nu_m (s^-1)   3 MHz, O and X  5 MHz, O and X  10 MHz, O and X
======  ============  ==============  ==============  ===============
70 km   3.3e6         10 and 20 %     5 and 12 %      1.9 and 3.1 %
80 km   6.7e5         0.6 and 3.6 %   0.3 and 0.8 %   0.1 and 0.1 %
======  ============  ==============  ==============  ===============

Coulomb collisions (nu_ei) do not grow with energy, so they have no nu_m.

The coefficients are in the section ``[collision]`` of ``defaults/physics.toml``, in SI units. The literature gives them for densities in
cm^-3: a value for cm^-3 is 1e6 times larger.
"""

from __future__ import annotations

import numpy as np
import numpy.typing as npt

from ..constants import KB_J_K
from ..contracts import FloatArray
from ..errors import InputError
from ..parameters import ParameterSet, default_parameters
from ._ratios import non_negative

# Form of each fit, nu = a n (1 + b Te^q) Te^p: the powers p and q
_POWERS = {"N2": (1.0, 1.0), "O2": (0.5, 0.5), "O": (0.5, 1.0), "He": (0.5, None), "H": (0.5, 1.0)}
_MEAN_TO_MONO_ENERGETIC = 2.0 / 5.0


def _temperature(te_k: npt.ArrayLike) -> FloatArray:
    te = np.asarray(te_k, dtype=float)
    if (te <= 0).any():
        raise InputError("te_k must be positive")
    return te


def electron_neutral_species_hz(
    species: str, density_m3: npt.ArrayLike, te_k: npt.ArrayLike, *, params: ParameterSet | None = None
) -> FloatArray:
    """Momentum-transfer frequency of electrons with one neutral gas (Schunk and Nagy, Ionospheres, Table 4.6).

    With n in m^-3 and Te in K (for n in cm^-3 the first coefficient is 1e6 times larger, for example 2.33e-11 for N2):

    - N2: 2.33e-17 n (1 - 1.21e-4 Te) Te
    - O2: 1.82e-16 n (1 + 3.6e-2 Te^0.5) Te^0.5
    - O: 8.9e-17 n (1 + 5.7e-4 Te) Te^0.5
    - He: 4.6e-16 n Te^0.5
    - H: 4.5e-15 n (1 - 1.35e-4 Te) Te^0.5

    Parameters
    ----------
    species : str
        "N2", "O2", "O", "He" or "H".
    density_m3 : array_like
        Density of the gas, m^-3.
    te_k : array_like
        Electron temperature, K. The N2 and H fits turn negative above 8264 and 7407 K, which is refused.
    params : ParameterSet, optional
        Coefficients; the shipped ones by default.

    Returns
    -------
    numpy.ndarray
        Collision frequency, s^-1.
    """
    if species not in _POWERS:
        raise InputError(f"species must be one of {', '.join(_POWERS)}, got {species!r}")
    params = params or default_parameters()
    (density,), te = non_negative(density_m3=density_m3), _temperature(te_k)
    p, q = _POWERS[species]
    key = f"collision.nu_en_{species.lower()}"
    shape = np.ones_like(te) if q is None else 1.0 + params.number(f"{key}_b") * te**q
    if (shape <= 0).any():
        raise InputError(f"te_k is too high for the {species} fit, which turns negative there")
    return np.asarray(params.number(f"{key}_a") * density * shape * te**p)


def electron_neutral_hz(
    te_k: npt.ArrayLike,
    *,
    n2_m3: npt.ArrayLike = 0.0,
    o2_m3: npt.ArrayLike = 0.0,
    o_m3: npt.ArrayLike = 0.0,
    he_m3: npt.ArrayLike = 0.0,
    h_m3: npt.ArrayLike = 0.0,
    params: ParameterSet | None = None,
) -> FloatArray:
    """Momentum-transfer frequency of electrons with a mixture of neutral gases, s^-1: the sum of `electron_neutral_species_hz`."""
    _temperature(te_k)
    n2, o2, o, he, h = non_negative(n2_m3=n2_m3, o2_m3=o2_m3, o_m3=o_m3, he_m3=he_m3, h_m3=h_m3)
    gases = {"N2": n2, "O2": o2, "O": o, "He": he, "H": h}
    present = {k: v for k, v in gases.items() if (v != 0).any()}
    total = np.zeros(np.broadcast_shapes(np.shape(te_k), *(v.shape for v in gases.values())))
    for species, density in present.items():
        total = total + electron_neutral_species_hz(species, density, te_k, params=params)
    return total


def electron_ion_hz(ni_m3: npt.ArrayLike, te_k: npt.ArrayLike, *, params: ParameterSet | None = None) -> FloatArray:
    """Momentum-transfer frequency of electrons with singly charged ions, s^-1 (Schunk and Nagy, Ionospheres, ch. 4).

    nu_ei = 5.45e-5 n Te^-1.5 with n in m^-3 and Te in K; in the literature 54.5 n Te^-1.5 with n in cm^-3. This is the
    rate of Spitzer with a fixed Coulomb logarithm of 15. With the logarithm ln(12 pi n lD^3), lD the Debye length, the ratio of the two is
    0.89 in the topside (1e10 m^-3, 3000 K), 1.17 at the F peak (1e12, 1000 K) and 1.23 in the E region (1e11, 300 K). It passes 1.23 only
    where the plasma is both dense and cold (1.36 at 1e12, 300 K).
    """
    (ni,), te = non_negative(ni_m3=ni_m3), _temperature(te_k)
    return np.asarray((params or default_parameters()).number("collision.nu_ei_a") * ni / te**1.5)


def mono_energetic_from_pressure_hz(pressure_pa: npt.ArrayLike, *, params: ParameterSet | None = None) -> FloatArray:
    """Mono-energetic frequency nu_m of the D region, s^-1, proportional to the pressure in Pa.

    nu_m = K p with K = 6.41e5 m^2 s^-1 N^-1, from 19 rocket flights in Scandinavia (Friedrich and Torkar 1983, as given by
    Friedrich 2016). Published values of K range from 5.8e5 to 9.9e5.
    """
    (p,) = non_negative(pressure_pa=pressure_pa)
    return np.asarray((params or default_parameters()).number("collision.nu_m_per_pa") * p)


def mono_energetic_from_density_hz(n_m3: npt.ArrayLike, te_k: npt.ArrayLike, *, params: ParameterSet | None = None) -> FloatArray:
    """Mono-energetic frequency nu_m in air of density ``n_m3``, s^-1, for electrons of any temperature.

    nu_m = n k Te K(Te) with K = 2.637e6 Te^-0.5 + 4.945e5 m^2 s^-1 N^-1: the rate n v sigma of an electron at the most probable speed
    v = sqrt(2 k Te/m), with the cross section sigma of air from the laboratory (Aggarwal and Setty 1980; Friedrich 2016, Handbook of the
    Lower Ionosphere, eq. 2.9 and 5.3). K falls from 7.10e5 at 150 K to 6.47e5 at 300 K.

    - Where the electrons are as warm as the air, n k Te is the pressure p, and this is K(Te) p. At 190 to 220 K it is then 5 to 7 % above
      `mono_energetic_from_pressure_hz`, whose constant K was fitted to rocket flights.
    - Where they are hotter, the rate grows, almost in proportion to Te. K(Te) times the pressure of the air would *fall* instead, by 5 %
      from 200 to 300 K, where the rate is 43 % higher.

    A part of sigma does not depend on the speed, so the collision rate is not exactly proportional to the energy, as Sen and Wyller assume.

    Parameters
    ----------
    n_m3 : array_like
        Density of all neutral gases together, m^-3. The mixture is that of the ground, which holds up to about 100 km.
    te_k : array_like
        Electron temperature, K.
    params : ParameterSet, optional
        Coefficients; the shipped ones by default.
    """
    (n,), te = non_negative(n_m3=n_m3), _temperature(te_k)
    p = params or default_parameters()
    k = p.number("collision.nu_m_warm_a") / np.sqrt(te) + p.number("collision.nu_m_warm_b")
    return np.asarray(k * n * KB_J_K * te)


def mono_energetic_from_momentum_transfer_hz(nu_en_hz: npt.ArrayLike) -> FloatArray:
    """nu_m = 2/5 nu_en: exact when the collision rate is proportional to the electron's energy, close to it for air in the D region."""
    (nu,) = non_negative(nu_en_hz=nu_en_hz)
    return np.asarray(_MEAN_TO_MONO_ENERGETIC * nu)


__all__ = [
    "electron_ion_hz",
    "electron_neutral_hz",
    "electron_neutral_species_hz",
    "mono_energetic_from_density_hz",
    "mono_energetic_from_momentum_transfer_hz",
    "mono_energetic_from_pressure_hz",
]
