# Changelog

All notable changes to `ecco_insitu`. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/); versions follow
[Semantic Versioning](https://semver.org/). Every change to the code goes under **Unreleased**
until a version is tagged. Say whether a change alters the processed profiles ("**Science:**"),
since those changes need the regression reference regenerated on purpose
(`python tests/regression/make_reference.py`).

## [Unreleased]

### Changed (2026-11-07)
- **Science (file types only):** step 12 (compaction) now runs by default (`run.compact: true`), in float32 mode:
  the (iPROF, iDEPTH) float64 profile arrays become float32 (weight codes int32), everything else is copied as is.
  `ecco_arrays/` halves (17 → 8.2 GB on the 2026-10-27 inputs); values change only by float32 rounding (at most
  6e-8 relative). `ecco-insitu run --no-compact` restores the float64 output. The regression reference was
  regenerated for this (`yearly/*__ncei_step_12.nc`, float32 arrays); with `--no-compact` the chain still matches
  the previous reference exactly. The comparison now ignores `documentation/provenance.json` / `code.patch` (how a
  run was made, not what it produced) and the `assistant` settings.

### Added
- Production hardening, Phases 1–5 (details in `docs/production_hardening_report.md`):
  - regression and unit tests (`tests/`, `python -m pytest`);
  - settings files: `src/ecco_insitu/defaults.yaml` + `config/local.yaml` + `--config` / `--set`;
    every run saves `documentation/run_config.yaml`;
  - input checks against a written contract (`docs/input_contract.md`), `ecco-insitu validate`;
    per-run `documentation/run_summary.txt`; exit code 3 when input files failed;
  - climatology contract and `ecco-insitu climatology [--build | --prebake]`; pre-baked files are
    used only if made from the current climatology;
  - the `ecco_insitu` package (`src/` layout, `pip install -e .`) and the `ecco-insitu` command;
  - API documentation (Sphinx, `docs/sphinx/`).

- **Science:** WOD quality flags (`src/ecco_insitu/wod_flags.py`, `ecco-insitu wod-flags`,
  `chain.apply_wod_flags`, `paths.wod_std_dir`). Before step 01, the chain adds WOD's per-level flags
  (`prof_Tflag`, `prof_Sflag`, from WOD's standard-level files at NCEI, matched by WOD cast number) to
  every WOD profile, and step 06 test 2 zeroes the flagged values, as in the original MATLAB chain. The
  input files carry no flags, so before this, values WOD flags as bad had full weight; this was
  the main cause of the higher XBT cost in the 20261021 run. New dependency: `wodpy`.
- **Science, pending approval (KI-19):** `chain.wod_flags_extend_levels` (default 2). A value beyond a
  cast's WOD standard levels takes the nearest level's flag only if the cast's last 2 levels at that
  end are both flagged (1 = whenever the end level is flagged; 0 = never). At most 0.09% of a
  source's values.

- **Science, decided by the user, to be confirmed by the team (KI-21):** step 06 code 12,
  `chain.xbt_max_depth` (default 2900 m). XBT values deeper than the limit get zero weight. It removes
  10 questionable values at 3000 m (two ships, 1994–95) and nothing else.


### Added (internal / not part of the main workflow)
- `src/ecco_insitu/model_comparison/mds_to_nc.py`: `ecco-insitu mds-to-nc` — model
  equivalents `.equi.data` → NetCDF, bit-identical to MITprof_gcm2nc.m on v4r6 iter47.
- `ecco-insitu model-cost` (offline cost as ECCO v4r6 `cost_profiles.F`), `model-cost-bars`,
  and `model-cost-versions` (cost breakdown by type, year, latitude band, depth band).

### Changed
- Every NetCDF file the chain writes (yearly, step 11, step 13) has the global attribute
  `ecco_insitu_version` (e.g. `ecco_insitu 1.0.0.dev0`), and `run_config.yaml` names the version, so
  any output can be traced to the code that made it. Step 13 files' `created_by` is now
  `ecco_insitu.packing`. The regression reference was regenerated for this; **only these two global
  attributes changed**, and all data values are identical.
- Every script is now an `ecco-insitu` subcommand. `NCEI.py` → `ecco-insitu steps`;
  `run_ncei.sh` → `ecco-insitu run`, with options renamed: `-S` → `--no-scaling`, `-p` → `--plots`,
  `-c` → `--compact`, `-A` → `--no-pack`, `-C` → `--config`, `-s` → `--set`.
- Controller messages go through Python `logging`; the per-file step lines are unchanged.
- **Science:** none. Every data value is bit-identical to the outputs before the hardening work
  (commit 7fa2cb5); only the provenance attributes above were added.

### Known issues
- Recorded in `docs/known_issues.md` (KI-1 to KI-17), not yet fixed.

### Fixed
- `check-qc`: the interpolation-displacement check built an iPROF × iPROF array (nonsense counts,
  out of memory on large files; KI-20).
- `build_woa23_climatology` called `step06.calculate_potential_T`, which is in step05.
- Changing the climatology could silently keep using pre-baked files made from the old one.

### Removed
- The `pdb` imports and `set_trace` calls; the hard-coded `/Users/...` paths.

## Before 2026-10-23

See `PROJECT_LOG.md` for the history of the chain up to the hardening work (the double-conversion
fix of 2026-10-21, the high-latitude σ, step 13 packing, ...).
