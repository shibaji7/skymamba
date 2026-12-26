One file per part of the package (`physics.toml`, `raytrace.toml`, ...), read by `skymamba.parameters`. Every entry needs four fields:

    [ray3d]
    max_step_km = { value = 5.0, unit = "km", status = "assumed", source = "why this value" }

Status is `sourced` (read in the document that the source names), `assumed` or `unknown` (then the value is "TBD"). Section names are used once in the whole folder.
A value that the code does not read must not be here: a user would change it and nothing would happen.
