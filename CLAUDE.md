# CLAUDE.md

Derived from `WORKING_CONVENTIONS.md`, kept in the sibling `conventions/` folder.
Adopted: §1–5, §8–17.
Dropped for now, because no need has appeared yet: §6 (generated artifacts) and §7 (per-unit notes).
Re-add a dropped section when a need appears, and say so here.

Overrides of the template:
- §1: the working documents live in `convention-docs/`, not at the repo root; only this file stays at the root.
- §11: `convention-docs/` is git-ignored, so commits, PRs and code comments refer to GitHub issue numbers (`#165`), never to local log IDs (`BUG-002`).

## What this repo is

`pymultifit` is a Python library that fits x-y data with one or more additive models, on top of `scipy.optimize.curve_fit`.
It depends on `plotez`, by the same maintainer, for plotting.

- `src/pymultifit/fitters/`: the fitters.
  `BaseFitter.fit` and `MixedDataFitter.fit` each make their own `curve_fit` call, so a change to fitting has to be made in both.
- `src/pymultifit/result.py`: `FitResult`, the read-only description of a fit that the plotting and confidence-interval code works from.
- `src/pymultifit/ci.py`: bootstrap confidence intervals.
- `src/pymultifit/plot/`: `FitPlotter` and its drawing functions.
- `src/pymultifit/distributions/`, `src/pymultifit/generators/`: distribution functions and synthetic data.
- `src/tests/`: the tests.

## Working documents

Read `convention-docs/HANDOFF.md` first when resuming, then follow §15 of the conventions.

- `convention-docs/HANDOFF.md`: current state and what comes next.
- `convention-docs/BUGS.md`: bug and observation log.
- `convention-docs/VERIFY.md`: checks that someone else has to make.
- `convention-docs/PLAN.md`: phases of the 2.1.0 work.

They are not in git: they exist on one machine only, a fresh clone does not have them, and `git checkout` cannot restore them.
Edit them in place, and never delete or overwrite one without asking.

- Timestamps have a date, a time and an offset, in UTC: `2026-12-29T10:15Z`.
- Update the documents as things happen, not at the end of a session.
- Bugs that users can run into also get a GitHub issue; the log entry links to it.
- Say whether a claim is verified, inferred, assumed or unknown wherever that would change what to do next.

## Working boundary

- Work inside this repo.
- `../plotez` is a separate repo with its own `CLAUDE.md`; change it only when asked.
- Ask before force-pushing, deleting branches or tags, or deleting files that git does not track.

## Checks

```bash
.venv/bin/python -m pytest -q src/tests
black --check src/pymultifit/ -C -l 120
pylint --rcfile=./.pylintrc --fail-under=7 $(git ls-files 'src/pymultifit/**/*.py')
uv lock --check
```

- CI runs the tests and linters on Python 3.10 to 3.14.
- The full suite takes about a minute; split it by test file to run parts in parallel.
- `src/tests/test_fitters/data/*.npz` hold expected results from earlier code.
  Regenerate them only when a change in the numbers is intended, and say so in the changelog.
- A bug fix comes with a test that fails without it.
- Dependencies are listed in `pyproject.toml`, `environment.yaml`, `environment-dev.yaml` and `uv.lock`.
  `requirements.txt` and `requirements-dev.txt` are exported from the lockfile with the `uv export` command in their headers.

## Randomness

- Create one `np.random.default_rng(seed)` and pass that object on; don't use the global `np.random.*` functions in new code.
- Never re-seed inside a loop over runs that should be independent; use `rng.spawn(n)` for independent generators.
- Leave the seeds of existing tests alone unless the change is about them, because stored results depend on some of them.

## Commits

- Commit and push only when asked.
- Subject: `[<branch>-<major|minor>-N]`.
  `major` and `minor` are separate counters, and each continues from its own last tag on the branch.
- `major` is a substantive change: public API, behaviour or a refactor.
  `minor` is smaller work: fixes to docs, CI and packaging, and version bumps.
- Body: a plain numbered list of what changed, with identifiers in backticks.
  Write one sentence per line and don't wrap it.
- Commits made by Claude end with the `Co-Authored-By:` and `Claude-Session:` lines of that session.
  `Signed-off-by:` is the maintainer's own statement; never add it for them.
- Merging to `main`, tagging and publishing a release are done by the maintainer.
  Publishing a GitHub release uploads to PyPI.

## Prose

- In this file and in `convention-docs/`, write one sentence per line.
- Elsewhere, do the same for paragraphs that are being edited, and leave the others alone.
- `CHANGELOG.md` keeps its own style.
- Docstrings and comments keep the 120-character limit.
