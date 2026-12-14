# Requests from the team meeting (2026-12-02) and the move toward ECCO-Globe

Status: planning. Nothing here is built yet except where marked.

## 1. Per-bin time series of observations and model (requested)

When a bin is selected in the cost map explorer, plot its observations and model equivalents against time, at the
selected depth (or depth band): the model as a smooth line and the observations as points on top. People were more
interested in where a bin's high cost comes from than in single platforms' tracks.

What is needed:
- **Data:** the explorer has costs per (bin, level, year), not the values. The values per datum are in the run's
  profile files (observation y_j and model equivalent x_j, with time). A new per-bin file, written by
  `profile-analyze` or by the data viewer's export (which already has every profile per bin and level for the
  climatology and both models), served from S3 like the rest: one small file per bin, loaded on click.
- **The model "smooth curve":** two honest options. (a) The model equivalents themselves (x_j at each datum's time),
  drawn as points or joined in time; they are the model at the observation's place and month. (b) The model's
  monthly mean at the bin's center for every month (a continuous line, also where there are no observations);
  this needs the model's monthly fields sampled at the bin centers, which `monthly-estim` can do.
  Option (b) is the plot the boss described. Both can be shown.
- **Astropy:** astropy has no ready plot of this kind. What it has that fits is `astropy.timeseries.LombScargle`:
  for unevenly sampled data (as profiles are) it fits a smooth periodic model (e.g. the seasonal cycle, with
  `nterms` harmonics) and gives the curve at any time (`.model(t, frequency)`), plus `TimeSeries` / `BinnedTimeSeries`
  for resampling. A seasonal-cycle fit to the observations in a bin, drawn as a smooth curve beside the model's,
  would separate "the model's seasonal cycle is off" from "a few odd profiles". Checked in the astropy 8.0.3 wheel
  (`astropy/timeseries/periodograms/lombscargle/core.py`); web search wasn't available to look for other tools.
  Other astropy parts that could be useful later: `astropy.stats` (sigma clipping, robust statistics, bootstrap),
  `astropy.convolution` (smoothing with NaN handling), `astropy.modeling` (fitting simple models).

## 2. The assistant: consistency and a wish list (done 2026-12-03)

- **Same name, same region:** "mid Pacific" got different regions on two tries, because the model sometimes made up
  its own lon/lat box. Fixed: fixed boxes for "central tropical Pacific" (aliases mid / central / middle of the
  Pacific), and a rule that a named region is always passed as a name, never as a made-up box.
- **Wish list:** when no tool can answer, the model now marks it; the log keeps a separate line, and
  `ecco-insitu assistant-wishes` lists them (`--all` for every question). Already in the log: "from within a
  selected bin, can we get a timeseries of observation and model" (= item 1) and "why does the float with the
  largest cost have such large cost?" (no per-platform cost tool yet).
- **Skills (Claude Code):** a skill is a packaged set of instructions (and optionally scripts) that Claude Code loads
  when a task matches, for example "publish the site" (the exact steps, checks and who to ask), "add a region to the
  assistant", or "triage the wish list". They make repeated workflows here consistent between sessions. They are a
  feature of Claude Code (this tool), not of the site's assistant: the site's assistant is made consistent by its
  tools and instructions in `server.py`, which is what the fixes above did. Candidate skills: publish (replot →
  build → publish → verify live), wish-list triage (read `assistant-wishes`, propose a tool or a page for each),
  chapter edit (bookmark → edit → build both PDFs → check references).

## 3. Toward ECCO-Globe (github.com/ifenty/ECCO-Globe, live at http://137.78.251.47:8766)

What it is (surveyed 2026-12-03): a browser viewer for ECCO V4r4 monthly fields (1992–2017) on the native LLC90 grid,
Three.js/WebGL, plain ES modules, no build step; globe plus six flat projections (Equal Earth, Robinson, Mercator,
plate carrée, north and south polar stereographic), projected per pixel in a shader through a cell-id texture; up to
12 blended layers, linked panels, a timeline, an Analysis panel with hand-drawn time series / profiles / sections,
gridded observations (sea level, Argo Roemmich–Gilson, SST, SSS, sea ice) regridded to LLC90. No in situ profiles,
no costs. Module pattern: `initX(api)` with an api object exposing `lonLatAt`, `screenOf`, `projector`, `getSlice`, …
No license file, no CI.

How our layers would fit:

| ours | in ECCO-Globe | effort |
|---|---|---|
| cost per geodesic bin (explorer maps) | a new layer source: a cell-id texture for the 10,242 geodesic bins (as its `llc_grid.py` makes for LLC90) plus a value texture per depth/years; then every projection, blending and the globe work for free | moderate: one precompute script, one shader branch, a loader for our .bin files |
| bin outlines, region outlines, profile dots, platform tracks | the 2D overlay canvas with its `projector()` | small to moderate |
| click a bin | `lonLatAt` → nearest bin center | small |
| depth profile, clicked-bin panel, peak tool, region table, per-bin time series (item 1) | panels in its dock, drawn like analysis.js | moderate to large (they are most of our explorer's code) |
| the analyses (figures 01–14) | a panel listing them for the current class/reference, with the map beside: e.g. clicking a peak in analysis 03 sets the map's depth and opens the peak tool | moderate |
| the in situ data viewer (single profiles) | could stay separate, linked from a bin | — |

The natural order: (1) fork ECCO-Globe; (2) add the geodesic-bin cost layer reading our existing explorer data from
CloudFront; (3) the clicked-bin panel with the time series of item 1; (4) the analyses as a panel. Our data and
publishing (S3 + CloudFront, `publish-reports`) stay as they are; the fork only reads them. Open questions for the
boss: where the fork is hosted (his server is on the 137.78 network; is it reachable from outside?), whether he wants
our layers in his main branch or a fork that tracks it, and a license for the repository.
