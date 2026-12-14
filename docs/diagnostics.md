# Diagnostics: checks and reports on NCEI chain output

The tools are `ecco-insitu` commands; their code, and the helper modules, are in
`src/ecco_insitu/diagnostics/`. Each tool defaults to the newest
finished run (`profile_files_NCEI_processed_<ts>` with every file at step ≥ 11)
unless you pass a run directory.

| Command (script) | Question it answers | Typical time | Output |
|---|---|---|---|
| `ecco-insitu check-files` | Is the run complete and well-formed? | ~15 s | console; exit code 0 = PASS |
| `ecco-insitu check-qc` | Are the values scientifically plausible? | ~1 h | console |
| `ecco-insitu check-arrays` | Are the step 13 ECCO-ready files complete, correctly labeled, within the NOBSGLOB cap, and identical to the yearly files? | ~1 min per GB | console; exit code 0 = PASS |
| `ecco-insitu report-counts` | How many profiles UCSD delivered vs how many survive processing, per source / year / bin? | ~10 min (scan) + plots | `insitu_reports/report_<run>__<ts>/` (HTML, PNGs) |
| `ecco-insitu report-costs` | How big are the T/S costs vs climatology, per source / year? | ~1 min + report | `cost_reports/cost_<run>__<ts>/` (HTML + PDF, per-profile costs) |
| `ecco-insitu report-scaling` | What did step 11 do (counts, occupancy, mean scaling factor, per T/S)? | minutes | `processed_by_NCEI_profile_data/figures/figures_<ts>/` (PNGs) |

Default locations (input files, run folders, report folders, grid, climatology) come from
the chain settings: `config/local.yaml` (`run.*`, `diagnostics.*`, `paths.*`; see the main
README). Run folders hold
`yearly/`, `ecco_arrays/` (model-ready files only) and `documentation/` (step 13
summary files); every tool accepts the run folder and reads the per-year files from
`yearly/` (older runs, with source folders at the top level, still work).
`ecco-insitu check-arrays` reads the manifest from `documentation/` and flags any
non-profile file left in `ecco_arrays/`.

## After every chain run

```bash
RUN=<run.output_base>_<ts>          # the run folder

ecco-insitu check-files $RUN \
    --input_dir <run.input_dir> \
    --log z_logs/ncei_log_<ts>.log

ecco-insitu check-arrays $RUN          # the step 13 model-ready files

nohup ecco-insitu check-qc $RUN --summary > z_logs/qc_<ts>.log 2>&1 &
```

## Each tool

### `ecco-insitu check-files` — structural validation
Checks:
- **Completeness:** all files at the same final step; every input has an output or a logged failure (`--input_dir`, `--log`).
- **File structure:** required variables present; `prof_interp_*` shapes as the Fortran expects; every file on one depth grid (`--allow_mixed_grids` if step 08 trimming is on).
- **Weights:**
  - finite and ≥ 0;
  - no weighted fill (weight > 0 only where the value and its climatology are real);
  - every profile has some nonzero weight.
- **Bins and dates:** bins in range (unbinned land-cell profiles are a warning); valid dates that agree with `prof_date`.
- **Step 11:** scaling factors sum to exactly 1 in every bin-month, for T and S.

Run it on every new run, before using the output. Exit code 0 = PASS; warnings
(e.g. the few hundred profiles on land cells with no bin) don't fail the check.

### `ecco-insitu check-arrays` — the step 13 model-ready files
Compares `ecco_arrays/` with the `yearly/` files they were packed from, using the
manifest in `documentation/`. Checks:
- **Nothing lost or duplicated:** every yearly profile appears in exactly one
  packed file, and every per-profile variable is identical to the yearly file.
- **Packing rules:** one provenance per file; profiles in time order; one depth grid.
- **Year labels:** whole-year files never mix part of a year with other years, and
  their labels are whole calendar years (`YYYY0101`–`YYYY1231`).
- **Model limits:** no file puts more than `NOBSGLOB` profiles in any model tile
  (same grid, tile size and positions as step 13 used); the manifest's `NOBSGLOB` /
  `NFILESPROFMAX` match the files.
- **Folder contents:** `ecco_arrays/` holds only profile files.

Run it after every run that includes step 13 (it reads every packed file, so it
takes about a minute per GB). Exit code 0 = PASS.

```bash
ecco-insitu check-arrays <run_dir>
ecco-insitu check-arrays --yearly <dir> --arrays <dir> [--docs <dir>]
```

### `ecco-insitu check-qc` — scientific QC
Checks:
- **Cost outliers** (T and S) and climatology coverage. Profiles the chain's QC exempts from its cost
  tests (poleward of 60° on the CTD σ, i.e. without a high-latitude σ) are not flagged.
- **Positions:** interpolation displacement, interpolated position vs the declared one.
- **Physical consistency:** T/S water-mass envelope; T vs S weight mismatch.
- **Climatology:** WOA23 spot checks at fixed anchor points.
- **Regression:** comparison against an earlier run with `--baseline <old_run>`.

Use `--summary` for compact output. It prints only at the end, so run it with
`nohup ... &` as above.

### `ecco-insitu report-counts` — UCSD vs processed profile counts
UCSD-website-style (https://ecco.ucsd.edu/assim.html) profiles-per-year charts
per source, kept-fraction heatmaps, a summary table, and bin-count maps (10242
and 2562 bins; all sources and per source; all years and per year).

```bash
ecco-insitu report-counts                         # newest run
ecco-insitu report-counts --processed <run_dir>
ecco-insitu report-counts --reuse_index <report>  # re-plot without rescanning
ecco-insitu report-counts --sources ITP XBT_WOD    # quick test
ecco-insitu report-counts --per_year_pngs         # also one PNG per year
```
Definitions:
- **UCSD T / S:** the profile has at least one valid T (S) value.
- **processed T / S:** the profile has at least one nonzero weight, i.e. it is actually used. Climatology-filled S has zero weight and isn't counted.
- **effective:** the sum of the step 11 scaling factors over used profiles, roughly the Argo-equivalent count.
- **Bins:** UCSD profiles are binned with the same nearest-LLC90-cell lookup as step 02.

Caveat: the UCSD side is whatever is in `Interp_Profiles` *now*. If files were
moved out after the run was made, that source can show "kept" > 100%.

To make a PDF of the HTML page: open it in Chrome and print, or see how
`src/ecco_insitu/diagnostics/costs_report.py:to_pdf` uses headless Chrome.

### `ecco-insitu report-costs` — cost vs climatology
Computes `cost = (prof_V − prof_Vclim)² × prof_Vweight` for T and S at every
point that enters the fit (value, climatology and weight non-fill; weight > 0).
The final weight is γ / σ² × sf<sub>V</sub>, so every statistic and figure is
shown for **three versions**, to see what each factor does:
- **a)** nothing removed — the cost the model sees (γ · sf<sub>V</sub> · (ΔV/σ)²);
- **b)** step 11 sf<sub>V</sub> removed — γ · (ΔV/σ)²;
- **c)** γ and sf<sub>V</sub> removed — (ΔV/σ)², the misfit in σ units (100 = 10σ).

The explainer at the top says which version the run's QC step tested (it reads
the step order from the run's log: since 2026-10-12 QC runs before γ, so it
tested c).

Report contents:
- summary per version (median, mean, 99th percentile, max, profiles with a point
  ≥ 100, split within ±60° / north of 60°N / south of 60°S), per-source and per-source-year tables,
  distributions, maps of high-cost profiles, the largest outliers with provenance;
- the scaling factors γ, sf<sub>T</sub>, sf<sub>S</sub> (tables and distributions),
  and where and why sf<sub>T</sub> ≠ sf<sub>S</sub> (T-only profiles by source, map);
- profiles removed by QC and by decimation, per source and year (from the log).

Per-profile data for more plots: `costs/<source>/<file>__cost.nc` (per level,
with γ and sf) and `profiles.parquet` (one row per profile). Cost tables show
whole numbers from 1 up and two decimals below 1 (rounded down); the CSVs keep
full precision.

```bash
ecco-insitu report-costs                      # compute (~1 min) + report
ecco-insitu report-costs --report_only        # re-make report from newest cost dir
ecco-insitu report-costs --log <ncei_log>     # if the run's log is not in z_logs/
```

### `ecco-insitu report-scaling` — step 11 diagnostics
For T and S, 28 figures:
- profile counts on a 1° grid and per geodesic bin (global, NH, SH);
- P(≥1 profile per window);
- the mean scaling factor.

Also run by `ecco-insitu run --plots`.

```bash
ecco-insitu report-scaling <run_dir> [--window monthly|10day] [--dpi 150]
```

## Analysis site: `profile-analyze` → `profile-report` → deploy

These commands build the interactive cost explorer site at
<https://brucelaughlin.github.io/ecco-insitu/>.

**Step 1 — model equivalents** (once per model version, or when the model changes):
```bash
ecco-insitu monthly-estim --model V4r6 --estim_dir /path/to/monthly_mds
ecco-insitu monthly-estim --model V5r1 --estim_dir /path/to/monthly_mds
```
Reads monthly-mean MDS fields and writes `prof_Vestim` (model T/S at each profile
location and depth) into NetCDF files alongside the yearly processed profiles.

**Step 2 — compute analyses** (after every chain run):
```bash
ecco-insitu profile-analyze <run_dir> [--estim_dir <dir>] [-n 8]
```
Reads the yearly files from `<run_dir>/yearly/`, computes cost distributions,
per-geodesic-bin statistics, per-bin time series, and LombScargle seasonal fits,
and writes one NetCDF + figures folder per obs class under `<run_dir>/analysis_<ts>/`.

**Step 3 — build the report site**:
```bash
ecco-insitu profile-report --inputs <run_dir>/analysis_<ts> \
    --site <site_dir> [--title "V5r1 2026-11"]
```
Compiles all figures into an HTML + PDF report and writes the interactive viewer
files (map explorer, per-bin panels) under `<site_dir>/viewer/`.

**Step 4 — publish**:
```bash
ecco-insitu publish-reports <site_dir>
```
Pushes `<site_dir>` to the `gh-pages` branch of the analysis repository. The site
goes live at the URL set in the analysis repository's GitHub Pages settings.
Alternatively, sync `<site_dir>` to S3 for the CloudFront-served version.

**Overlay comparison** (optional — compare two runs or two models side by side):
```bash
ecco-insitu profile-compare --inputs <analysis_A> <analysis_B> --out <compare_dir>
ecco-insitu profile-report --inputs <compare_dir> --site <site_dir>
```

## Helper modules (`src/ecco_insitu/diagnostics/`)

| Module | Used by |
|---|---|
| `common.py` | paths, latest-run selection, source/subtype parsing, geodesic bin lookup and map rasters (both reports) |
| `counts_index.py`, `counts_timeseries.py`, `counts_maps.py` | `ecco-insitu report-counts` (scan → per-profile index; time-series figures; maps) |
| `costs_compute.py`, `costs_report.py` | `ecco-insitu report-costs` (compute + store costs; figures, HTML, PDF) |
| `profile_analyses/compute.py` | `ecco-insitu profile-analyze` |
| `profile_analyses/viewer.py`, `viewer.html` | `ecco-insitu profile-report --site` (interactive map explorer) |
