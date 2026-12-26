# Release

A release is a tag. Pushing `vX.Y.Z` starts `.github/workflows/release.yml`. It checks the tag against the version and the changelog and builds the package.
Only while the repository variable `PUBLISH_ENABLED` is `true` does it go on to TestPyPI, PyPI (after a manual approval) and a GitHub Release.
The variable is not set, so nothing is uploaded today.

## Once, before the first release (the owner)

1. PyPI, Publishing, "Add a new pending publisher": project `skymamba`, owner `shibaji7`, repository `skymamba`, workflow `release.yml`, environment `pypi`.
   The same on TestPyPI with environment `testpypi`. A pending publisher does not reserve the name; the first upload does.
2. GitHub, Settings, Environments: create `testpypi`, and `pypi` with yourself as required reviewer.
3. Read the Docs: import the repository. `.readthedocs.yaml` is ready.
4. Codecov: add the repository, and store its token as the secret `CODECOV_TOKEN` (GitHub, Settings, Secrets, Actions). Without it nothing is
   uploaded, and the tests still pass. The variable `CODECOV_UPLOAD` set to `false` turns the upload off.
5. `make publish-on`.

## Each release

1. Set `__version__` in `src/skymamba/_version.py` and the version and date in `CITATION.cff`, and move the `Unreleased` entries of `CHANGELOG.md` into
   `## [X.Y.Z] - date`. `make release-check` says whether they agree.
2. `make qa build`, and a green CI on `main`.
3. The owner tags and pushes: `git tag vX.Y.Z && git push origin vX.Y.Z`, and approves the `pypi` environment when asked.
4. Install it in a clean environment and try it.

A version number on PyPI can never be used again. If something is wrong after the upload, release the next version.
A tag pushed while publishing was off can be uploaded later with `make publish-tag TAG=vX.Y.Z`.
