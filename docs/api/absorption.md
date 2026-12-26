# Absorption

```{eval-rst}
.. automodule:: skymamba.absorption.vertical
   :members:
.. automodule:: skymamba.absorption.along_ray
   :members:
.. automodule:: skymamba.absorption.phase
   :members:
.. automodule:: skymamba.absorption.methods
   :members:
.. automodule:: skymamba.absorption.maps
   :members:
.. automodule:: skymamba.absorption.uncertainty
   :members:
.. automodule:: skymamba.absorption.empirical
   :members:
```

## Four methods for one column

```python
import numpy as np

from skymamba.absorption import compare_methods
from skymamba.contracts import Mode

alt_km = np.arange(60.0, 101.0)
air = 6.5e21 * np.exp(-(alt_km - 60.0) / 7.0)  # all neutral gases, m^-3
result = compare_methods(
    [10e6, 30e6],
    alt_km=alt_km,
    ne_m3=1e8 * np.exp((alt_km - 60.0) / 6.0),
    te_k=np.full(alt_km.size, 210.0),
    neutrals={"n2_m3": 0.79 * air, "o2_m3": 0.21 * air},
    b_enu_t=(0.0, 1.8e-5, -5.0e-5),
    mode=Mode.O,
)
for name, loss_db in result.absorption_db.items():
    print(f"{name:15s} {loss_db[0]:6.3f} dB at 10 MHz {loss_db[1]:6.3f} dB at 30 MHz")
```

```text
ah_schunk_nagy   1.814 dB at 10 MHz  0.239 dB at 30 MHz
ah_5_2           1.924 dB at 10 MHz  0.254 dB at 30 MHz
ah_3_2           1.163 dB at 10 MHz  0.153 dB at 30 MHz
sen_wyller       1.903 dB at 10 MHz  0.253 dB at 30 MHz
```

## The turning point

```{eval-rst}
.. automodule:: skymamba.absorption._turning
   :members: beyond_reflection, window_transmission, oblique_leak
```

## Collision frequencies in the absorption functions

```{eval-rst}
.. automodule:: skymamba.absorption._loss
   :members: NeutralShare
```
