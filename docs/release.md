# Public release process

Public releases are built only by GitHub Actions from a clean `vX.Y.Z` tag on
`main`. Local uploads are not supported.

This checkout uses the tracked `.githooks/` guards. An untracked
`RELEASE_BLOCKED` rejects local commits and pushes until the marker is staged
with the reviewed hardening commit. Once tracked, ordinary review commits may
be pushed, but the PyPI workflow remains fail-closed until a dedicated release
commit removes the marker.

Enable the tracked hooks once in every fresh clone:

```bash
git config core.hooksPath .githooks
```

## Release notes for 0.16.0

The package includes three new modules in `backtester.research`.
Use [the quarterly study guide](../_docs/cross-sectional.md#check-a-quarterly-study)
to compare a base run with rolling tests, capacity estimates and execution shocks.
Use the source checkout for the W42–W46 strategy classes.
The modules use existing dependencies. The release includes no market data or generated portfolio reports.

## Release notes for 0.15.0

The [fundamental research extension](../_docs/cross-sectional.md) replays versioned quarterly data for several companies.
W42–W50 expose their rules in each source file. W42 includes rank and z-score modes. The order simulator closes a successfully filled retry. [The changelog](../CHANGELOG.md) lists the strategy rules and limitations.
The package adds no required dependencies. Previous observation strategies keep their existing interface.

- The wheel includes the observation and ranking modules.
- The source distribution also includes the shared example runner, strategies and guide.
- Use the repository checkout for the nine fundamental notebooks and synthetic test files. The distributions exclude them.
- FMP and EODHD access are optional. Verify licensed coverage and timestamp semantics before interpreting a provider run.
- Check the source manifest, the two package archives and the tests for a delayed purchase after a sale.
- Check the published package version before you update the version link in the README.

## Release checklist

1. Confirm all required CI jobs pass on `main`.
2. Review every change to `release/public_artifacts.txt`. This file is the
   approved wheel/sdist boundary; undeclared runtime, strategy, and
   distributable documentation files fail CI.
3. Review `uv.lock` and any change to `quality/mypy-baseline.json`; the
   baseline must reflect a deliberate diagnostic review, not a CI bypass.
4. Update the version in both `pyproject.toml` and the fallback in
   `backtester/version.py`, then add the matching release section to
   `CHANGELOG.md`. Update the explicit "Current PyPI release" line in
   `README.md` after the version is confirmed on PyPI.
5. When repository launch behavior changes, keep `strategy.py`, `strategy.sh`,
   `strategy.bat`, `WINDOWS.md`, README examples, Windows CI, and the
   Windows/macOS/Linux paths on `/how-to-start` synchronized.
6. Remove `RELEASE_BLOCKED` only in the dedicated reviewed release commit.
7. Tag that exact commit as `vX.Y.Z` and push the tag. The publish workflow
   verifies that the tag is on `main`, the checkout is clean, tests and the
   full lint/format/type gates pass, and wheel/sdist payloads exactly match the
   approved manifest before trusted publishing is allowed.

If a build fails, fix it in a new commit and create a new version/tag. Do not
move or reuse a published tag, and never upload artifacts produced from a local
working tree.
