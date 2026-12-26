# Contributing

```bash
make env && make dev     # conda environment "skymamba", editable install
make qa                  # everything CI checks
```

- **Physics comes with a check that does not come from this code:** a closed form, a limit, a conservation law or a published value, with its source. Write it first.
- **A tolerance is never loosened to make a test pass.** If a result misses it, say so and leave the feature out or mark it experimental.
- **A number that changes** gets a changelog line with the old and the new value.
- **Parameters live in TOML** (`src/skymamba/defaults/`), not in the code: every coefficient and solver default, with its unit, status and source.
- `contracts.py` is frozen: changing it needs a decision record in `docs/dev/decisions/`.
- Units are in the names: `freq_hz`, `alt_km`, `ne_m3`. Conventions are listed in `skymamba/__init__.py`.
