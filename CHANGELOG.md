# Changelog

Changes that alter a number a user may already have say so, with the old and the new value.

## [Unreleased]

## [0.1.0] - 2026-12-26

First release. skymamba is still an alpha: names and numbers may change. Read the page "Accuracy and known limits" of the user guide before you use a result.

### Added

**Foundation**

- One description of the ionosphere (`Medium`) for every solver, structures that change any medium, and shared results (`RayPath`, `AbsorptionResult`,
  `WaveField`), in `skymamba.contracts`. SI units, except heights and ranges in km.
- Coefficients and settings in TOML files, each with unit, status and source. A file of the user can change any of them (`skymamba.parameters`).
- `import skymamba` is light: parts and optional packages load on first use. `SKYMAMBA_AUTO_INSTALL=1` installs a missing extra (off by default).
- Own errors and warnings (`skymamba.errors`), all below `PropagationError` and `PropagationWarning`.

**Physics**

- Refractive index, group index and polarisation of a magnetised plasma with collisions, for O, X and no field, at every angle: Appleton-Hartree
  and Sen-Wyller.
- Electron collision rates with N2, O2, O, He, H and ions, the pressure-proportional rate of the D region, and a rate from laboratory cross sections.
- Reflection of the O and X waves by sea, wet, medium dry or very dry ground, and how much of each leaves as the other.

**Ionosphere**

- Media from formulas, profiles and grids in latitude, longitude, height and time, with exact gradients. What is outside a grid is unknown (NaN) and is
  refused, not taken for free space.
- Climatology from PyIRI; readers for SAMI3, WACCM-X, GEMINI3D, GITM and WAM-IPE, each run on real files; neutral atmosphere from NRLMSIS 2.1.
- Geomagnetic field as a vector: `IgrfField` (IGRF-14, 1900 to 2030, part of the package; within 1 nT of the calculator of the British Geological
  Survey) and `DipoleField`.
- Travelling disturbances, sporadic-E layers with patches, tilt and billows, plasma bubbles, random irregularities.

**Rays**

- Vertical soundings, rays in the great-circle plane, rays in three dimensions, and O and X rays with the vector magnetic field.
- Several hops, also O on one hop and X on the next; homing between two places, following the same rays in time, Doppler shift, amplitude and phase from
  the spreading of neighbouring rays.

**Soundings**

- Vertical ionograms with sporadic E and what is seen through it, oblique ionograms, maximum usable frequency, skip distance and coverage. Oblique
  ionograms, MUF, skip distance and coverage also for the O and X waves (experimental). Tables are written as CSV with units and settings, and read back exactly.

**Absorption**

- Straight up and along a ray, for O, X and no field, with nothing left out at the turning point; maps, highest affected frequency, excess phase, spread
  from uncertain input, and the term of ITU-R P.533 and the four methods of Chakraborty et al. (2021) to compare with.

**Full wave**

- Level layers at any angle, with collisions and a magnetic field (`layers1d`), and phase screens.

**Scintillation**

- S4, sigma-phi, spectra and time series behind irregularities, by phase screens, and weak-scatter theory to compare with.

**Figures and documentation**

- `skymamba.plots`, flat figures, and `skymamba.plots3d`, rays and power over the round Earth, also to turn in a browser.
- A user guide, the equations, a reference and examples. Every code block of the documentation is run by the tests.
