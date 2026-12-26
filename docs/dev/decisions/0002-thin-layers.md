# 2. Media declare their thin layers (2026-12-23)

- **Problem.** The independent check of the 3D rays sent 89 rays at a sporadic-E layer 0.3 km thick with sharp edges. 81 went through without a sign, where they
  should have been reflected: no step had ended inside the layer. Error control cannot notice a layer that no point has touched.
- **Decision.** `contracts.ThinLayer` and an optional method `thin_layers()` of a medium or a structure. Solvers shorten their steps there, and only there.
  `PerturbedMedium` collects the layers of its parts.
- **Horizontal scale.** `horizontal_scale_km` was added for steep billows and bubble walls, which a level ray meets from the side.
- **Alternatives.** Short steps everywhere: slow, and there is always a thinner layer. A warning in the documentation: a silent wrong answer all the same.
- **Limit.** A medium that has the method missing is sampled at the solver's own step, as before. This must be said where the step is documented.
