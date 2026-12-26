# PHaRLAP

skymamba does not contain PHaRLAP, no part of it, and does not download it. It also does not run it: today it only finds your own copy, so
that a script of yours can use it for comparisons.

PHaRLAP is written and distributed by the Australian Defence Science and Technology Group. Get it from
[its official page](https://www.dst.defence.gov.au/node/1870),
under the terms given there. Unpack it, and tell skymamba where it is, in the environment:

```bash
export SKYMAMBA_PHARLAP_DIR=/path/to/folder   # the folder that holds pharlap_<version>
```

or in the call:

```python
from skymamba.errors import PharlapError
from skymamba.pharlap import find_pharlap

try:
    folder = find_pharlap("/path/to/folder", version="4.5.3")
except PharlapError as problem:
    print(problem)
```

Without a version you get the newest copy in the folder. If there is none, the error says where to download it and how to name the folder.
