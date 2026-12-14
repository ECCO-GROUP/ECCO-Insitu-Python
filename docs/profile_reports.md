# Profile reports: how they are made and published

This document describes the profile analysis reports (the interactive web pages on GitHub Pages) as of
2026-10-30: what makes them, what is in them, the choices made, and how publishing through GitHub works.
It is not part of the documentation website.

Code: `src/ecco_insitu/diagnostics/profile_analyses/` (`compute.py`, `report.py`, `viewer.py`,
`viewer.html`, `publish.py`, `compare.py`).

**Cost parts, named ECCO-first (since 2026-11-20):** ECCO's cost is the **ECCO anomaly term** plus the **ECCO mean term**
(V4r6's published settings: `ALLOW_PROFILES_SAMPLESPLIT_COST` in `PROFILES_OPTIONS.h`; `cost_profiles.F` computes only
those two, and `profiles_cost_final` adds them to the total). The **total misfit** (the "unsplit" cost; `unsplit` in
data keys and links) is shown for comparison and is not part of ECCO's fit. V5r1's settings are not known; assumed the
same. The figures, explorer, guide and chatbot use these names, ECCO's terms first; the explorer opens on the mean term.

**Analysis 03 on one denominator (since 2026-11-20):** every line is per datum of the level, divided by its number of
data |D_k|: the ECCO anomaly term Σ_j J^a_j / |D_k|, the ECCO mean term Σ_B J^m_B / |D_k| (before: the mean over bin
sets, larger by the mean number of data per bin set), their sum **ECCO cost** (a new line, so the lines add up), and the
total misfit Σ_j J_j / |D_k| dashed for comparison (`mean_term_per_datum` in `compute.py`; computed from the saved
per-bin mean term, so a replot is enough). Check (PFL T vs V4r6, true weights): the mean term's share of ECCO's cost
is 1.0 % at 100 m, 1.3 % at 1000 m, 6.6 % at 2000 m and 49.8 % at 2400 m, as in the cost chapter's table. The
explorer's mean-term map stays per bin and level, which is the right scale for comparing bins.

**Everything on one footing (since 2026-11-20, evening; revert: git tag `before-consistent-mean-term-2026-11-20`):**
analysis 03's three ECCO lines divide by the level's split data (in a bin set), so anomaly + mean = ECCO cost exactly
(checked to 2e-16); the total misfit stays over all data (incl. ~1.4×10⁴ of 4.4×10⁸ without a bin). Analysis 11: every
part per datum of (5° band, level), data and mean term both in their bin center's band, one color scale (per-(bin,
level) counts from the saved viewer sums, `_binlev` in `compute.py`). The explorer's depth profile, region table and
top-bins table: the mean term per datum, Σ_B J^m_B / Σ_B n_B (equals analysis 03 over all bins). Analysis 12's legend
counts the data outside 10⁻⁴–10⁵ or 0. Analysis 13 and the comparison tab state which offsets/data they use. The
math: Section 8 and Appendix B of the cost chapter (`~/ecco/yip/docs_exports/cost_terms/`).

## 1. From a chain run to a published report

```bash
# 1. model equivalents (approximate, from v4r6 monthly means), once per run
ecco-insitu monthly-estim --theta <THETA_mon_mean dir> --salt <SALT_mon_mean dir> \
    --data <run>/ecco_arrays --out <equiv dir>/netCDF

# 2. the analyses: reads every profile once per pass (two passes), ~40 min for a full run
ecco-insitu profile-analyze --run <run>/yearly --model-equivalents <equiv dir>/netCDF --out <analysis dir>

# 2b. figures only, from the saved results (minutes): after any change to labels, layout or colors
ecco-insitu profile-analyze --replot --out <analysis dir>

# 3. the web pages (--bin-viewer: the run's in situ data viewer, published as in docs/bin_viewer.md)
ecco-insitu profile-report --site --inputs <analysis dir> --out docs/reports/<report name> \
    --bin-viewer https://brucelaughlin.github.io/ecco-insitu/bin_viewer/<run name>/

# 4. publish: every page to the site repository (site.repo, https://brucelaughlin.github.io/ecco-insitu/), the explorer
#    data (~860 MB) to S3 + CloudFront (site.s3_bucket); give every report and data viewer to keep on the site
ecco-insitu publish-reports docs/reports/<report name> --bin-viewer-folder ~/ecco/yip/bin_viewer_data/<run name>
#    (needs the AWS CLI signed in: aws login --profile ecco-site; the data viewer's own data first, docs/bin_viewer.md)
```

A full re-analysis (step 2) is needed only when a calculation changes. Everything else (titles, legends,
colors, layout, which split the figures use) is a replot (2b) plus steps 3–4.

Where things are on this machine (2026-10-30):

| What | Where |
|---|---|
| analysis results (NetCDF + figures) | `~/ecco/yip/insitu_reports/profile_analyses_20261028_142247/` (run 142247), `.../profile_analyses_20261027/` (run 011321) |
| report sites (made by step 3) | `ECCO-Insitu-Python/docs/reports/profile_report_20261027_142247/`, `.../profile_report_20261027/` |
| model equivalents | `~/ecco/yip/ecco_v4r6_model_data/model_equivalents_20261028_142247/`, `.../model_equivalents_20261027/` |

## 2. What `profile-analyze` computes

Per obs class (CTD, glider, ITP, MEOP, mooring, Argo, XBT) and cost type (`vs_clim`: WOA23 1991–2020;
`vs_model`: v4r6 monthly means sampled at the profiles; `vs_run_b`: a second set of monthly means), for
T and S:

- **Weight versions:** `final` (γ·sf/σ², as ECCO), `nosf` (γ/σ²), `true` (1/σ², "cost per datum").
- **Unsplit** cost: w·(V − V_ref)².
- **Split** cost, as ECCO v4r6's `cost_profiles.F`, in two terms, with V̄ and V̄_ref the time means of the
  points in each geodesic bin and depth level (all years pooled):
  - **anomaly term**, per point: w·((V − V̄) − (V_ref − V̄_ref))²;
  - **mean term**, per bin and level: w̄·(V̄ − V̄_ref)², w̄ = 1/max(s/n, s/9), s = mean(1/w), n = points.
- The split is computed twice: with each class's **own** bin means, and with bin means **pooled** over all
  classes (what `cost_profiles.F` does). Which one the figures show is a setting (section 3).
- Everything is saved in one NetCDF per class and cost type (`analysis_<class>_<run>_<cost type>.nc`),
  including the bin means, the mean term per (bin, level), cost per bin and depth band, and, for the map
  explorer, the cost per datum and the signed misfit summed per non-empty (year, bin, level), stored
  sparsely (`viewer__*` variables).

**Checked:** the pooled anomaly cost and mean term equal `ecco-insitu model-cost` (which reproduces the
team's v4r6 cost bars) on run 20261027 vs_model, to the reported precision; a unit test checks the same
on synthetic data. Not yet checked against a model run's own cost output.

## 3. The report and the choices made

The report page (`index.html`): tabs for obs class, cost type, and analysis, with extra rows where they apply
(**Cost**: ECCO mean term / ECCO anomaly term / total misfit for 10 and 11; **Depth**: standard depth bands for 09 and
10). The analyses, in six groups (named under the buttons; `ANALYSIS_GROUPS` in `report.py`; numbered in this order
since 2026-11-30, with the same numbers in the figure file names, the NetCDF variable prefixes `a01`…`a14`, the
report's `?an=` links, the guide, the questions page and the chatbot):

| group | analyses |
|---|---|
| the data | 01 observations per month and depth band; 02 global mean T and S vs depth |
| cost vs depth | 03 cost per datum vs depth (ECCO's two terms, ECCO cost, total misfit); 04 the ECCO mean term per bin set M_k and the offsets b_B (mean and mean absolute, in °C or psu); 05 cost per datum in σ units (true weights: ECCO anomaly term, total misfit); 06 depth ranges |
| cost vs time | 07 cost per datum per month; 08 total cost per month |
| cost in space | 09 map (sum); 10 map (per datum); 11 zonal mean vs depth |
| distribution | 12 histogram of the cost per datum |
| checks and variants | 13 inside vs after the climatology's years; 14 own vs pooled bin means |

Analysis 04 (since 2026-11-30): M_k = (1/|B_k|) Σ_B J^m_B, the mean over the level's bin sets, which is analysis 03's
per-datum mean term times n̄_k = |D_k|/|B_k| (checked exactly, PFL T vs V4r6). Analysis 03 answers how much the
offsets weigh in ECCO's cost; analysis 04 how biased a typical bin is. The offsets are drawn as ref − obs, the
misfit's sign on the rest of the site (saved as `bias_own_<V>` = obs − ref). Levels with < 30 bin sets are not drawn. Figures share axis and color ranges across cost
types, and have the same layout in every class. Click a figure to see it full width. The side panel has
the description and Terminology. Top right, from left: **Guide** (`guide.html`, the user manual: every page, and how the attribution tools work, with the formulas; written from `diagnostics/profile_analyses/guide.py`), **Notes & errata** (outlined button: interpretation,
data notes, open decisions and corrections), **Cost map explorer** (the interactive cost maps, below) and
**In situ data viewer** (the observations themselves; a web copy of the original geodesic-binning app,
`docs/bin_viewer.md`). Both explorer buttons open on the class shown in the report, in the same tab; the
viewer's "← report" button goes back to it. The viewer button appears only when the report is built with
`--bin-viewer <URL>` (step 3 below).

Choices made, all reversible:

| Choice | What we did | To change |
|---|---|---|
| Split in the figures (2026-10-29) | each class's **own** bin means, so both terms are per class (the team's per-class rule); the pooled `cost_profiles.F` version is analysis 14 and, for the mean term, in Metadata | `ecco-insitu profile-analyze --replot --split pooled --out <dir>` (or `CORE_SPLIT` in `compute.py`); no re-analysis |
| Depth bands for the map images (2026-10-29) | 0–50, 50–100, 100–250, 250–500, 500–1000, 1000–2000, 2000–4000 m and deeper, plus all depths | `MAP_DEPTH_BANDS` in `compute.py` (re-analysis) |
| Map explorer time resolution (2026-10-31) | 1-year blocks, 1992–2026 (was 5-year until 2026-10-31); stored sparsely | `VIEWER_YEAR0`, `VIEWER_BLOCK_YEARS`, `VIEWER_N_BLOCKS` in `compute.py` (re-analysis) |
| Mean-bias diagnostic (2026-10-31) | signed misfit per bin, any years; shown separately from the costs | `_add_viewer` in `compute.py`, `viewer.html` |
| Flagged spikes (2026-10-30) | a level whose mean cost per datum (true; total misfit or ECCO anomaly term; ≥ 30 points) is > 0.5 and ≥ 1.4× the median of the levels 300–1000 m above and below | `_spikes` in `viewer.py` (rebuild the site only) |
| Analysis 02 (2026-10-28) | every weighted observation, the same in every cost-type tab | see Notes & errata in the report for the old behavior and how to revert |

## 4. The cost map explorer

`viewer.html` draws the maps in the browser instead of loading images, so any combination is available:
obs class, cost type, variable; cost (ECCO mean term, ECCO anomaly term, total misfit, number of points; opens on the mean term); depth
(all, any single level, 100 m bands, the 97 levels in 15 or 30 groups, or the automatically flagged spike
levels); time (all years, or any range of years with the two-handled slider, or one year at a time; not
for the mean term, which is defined over the whole record). Hover a bin for its value; the color bar has
ticks; a log color scale and a fixed maximum are available. A **Guide** on the page explains every option.

**Mean-bias diagnostic** (its own row, separate from the costs): the signed misfit, observation minus
reference, averaged per bin over the selected depths and years, in °C or psu, on a red–blue scale centered
on zero. It is not a cost term. ECCO's mean term is defined over the whole assimilation period (the window
the estimate is fit over), so a per-period mean *term* would not be ECCO's; but the signed offset over
chosen years shows whether it drifts (model drift, instrument or region changes, ocean change against a
fixed climatology). Checked: over all years it reproduces the per-bin bias saved by `profile-analyze`.

How it works: `profile-report --site` writes `viewer/`:

- `grid.json` and `grid_<view>.bin`: for each view (global equal area from Australia's western tip,
  north and south polar stereographic), the geodesic bin under each pixel, and the coastline;
- `<class>__<cost type>.bin`: for every non-empty (bin, level, year) the mean cost per datum unsplit and
  anomaly, the point count and the mean signed misfit; and the mean term per (bin, level). Stored as gzip of 16-bit
  values (3 significant digits; values below ~6×10⁻⁵ lose precision but are zero on every color scale).
- `index.json`: the files, depth levels, blocks, level groups and flagged spikes.

The browser downloads one class's file when it is first selected (sizes in section 4 of the HANDOFF /
the build output: a few hundred kB for small classes, tens of MB for Argo). **Checked:** decoding the
files reproduces analysis 03's mean cost per datum at the levels tested.

The explorer needs a web server (GitHub Pages, or `python -m http.server` in `docs/reports/` for a local
look); opening `viewer.html` straight from the disk doesn't work, because browsers block file downloads
from `file://` pages.


**Below the maps (since 2026-11-02):** a *depth profile* of the current selection (each level's mean over
bins, as analysis 03) with a **same bins at every depth** option (only bins with data at every level of a
chosen range, so sampling changes don't masquerade as signal), and a **clicked bin** panel (click a bin:
per-level costs, mean term, obs − reference, a per-year chart, and a link that opens the in situ data viewer
zoomed in on that bin at the same class, reference, depth and years). Attribution example:
`~/ecco/yip/cost_comparisons/pfl_2400m_spike/README.md`.

## 5. Publishing through GitHub

### The pieces

- **The repository** `brucelaughlin/ECCO-Insitu-Python` (GitHub). Branches are separate lines of commits.
- **`main`**: the code and the documentation sources. Everything is developed here.
- **`gh-pages`**: only the published report sites. It has **no history**: every publish replaces it with
  one new commit (a force push), so it always holds exactly one copy of the reports.
- **GitHub Pages**: GitHub's web hosting. It serves whatever a deploy uploads, at
  `https://brucelaughlin.github.io/ECCO-Insitu-Python/`.
- **GitHub Actions**: GitHub's automation. The workflow `.github/workflows/docs.yml` ("docs") is what
  deploys to Pages. The repository's settings (Settings → Environments → github-pages) allow deploys
  from `main` only, so the workflow always runs on `main`.

### What the docs workflow does

1. Checks out `main` and builds the documentation website (Sphinx, from `docs/sphinx/`).
2. If the `gh-pages` branch exists, copies its report folders into the built site.
3. Uploads the result to GitHub Pages.

It runs on every push to `main`, and when started by hand (Actions → docs → Run workflow).

So the documentation always comes from `main` and the reports always come from `gh-pages`, and any deploy
publishes both.

### Why the reports are not on `main` any more

Git keeps every version of every file on a branch forever. The report sites are large (~170 MB each,
mostly figures) and change completely at each rebuild, so committing them to `main` (as until 2026-10-29)
added their whole size to the history every time: the repository grew to ~210 MB in three days. On
`gh-pages`, which is replaced at each publish, old versions are discarded and nothing accumulates.

`docs/reports/` is now in `.gitignore`: the folder still exists on this machine (it is where
`profile-report --site` writes), but git on `main` ignores it.

The old report images are still in `main`'s history (~210 MB). Removing them would mean rewriting the
history of `main` (every commit changes, and every clone has to be replaced); not done.

### Day to day

| To | Do |
|---|---|
| update a report | `profile-report --site ... --out docs/reports/<name>`, then `ecco-insitu publish-reports docs/reports/<name> [other reports]`, then Actions → docs → Run workflow (or push to `main`) |
| change code or documentation | commit and push `main` as usual; the deploy keeps the published reports |
| add a report (new URL) | as above with a new `<name>`; list every report to keep, or use `--keep-others` |
| remove a report | publish the others without it (or delete it locally and publish what is left) |
| check before publishing | `ecco-insitu publish-reports ... --dry-run`, or look locally: `cd docs/reports && python -m http.server`, then open `http://localhost:8000/<name>/` |

A report's URL is `https://brucelaughlin.github.io/ECCO-Insitu-Python/<name>/`. Figure links carry a
version tag from the image's content (`...png?v=<hash>`), so a changed figure is never shown from a
browser's cache.

`publish-reports` starts the deploy itself if the GitHub command-line tool `gh` is installed and logged in
(`brew install gh`, `gh auth login`); otherwise it prints the one manual step.

### If something goes wrong

- **A report URL gives 404:** the deploy hasn't run since the publish (run the docs workflow), or the
  report wasn't in the last publish (publish it again, with the others).
- **The deploy failed** (red X in Actions): open the run to see the step. A failure in "Build" is the
  documentation (Sphinx treats warnings as errors); the reports are only copied in afterwards.
- **Old figures show:** reload; the version tags make this rare.
