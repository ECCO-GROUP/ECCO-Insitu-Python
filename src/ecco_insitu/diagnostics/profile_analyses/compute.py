"""
Profile analysis framework — compute step.

For each obs class (source), read all chain output files and compute the
standard analyses.  Save as per-source NetCDF files plus figures.

    ecco-insitu profile-analyze --run <run_dir> --out <out_dir>
                                [--sources XBT CTD_WOD ...]
                                [--model-equivalents <dir>]
                                [--run-b <dir>]
                                [-n N]

    ecco-insitu profile-analyze --replot --out <out_dir>    # redraw the figures only, from the
                                                            # saved NetCDF (about a minute)

The analyses (per obs class, for each cost type and split/unsplit mode), in six groups:

  The data
  1.  Number of observations per month and depth band
  2.  Global mean T and S vs depth
  Cost vs depth
  3.  Cost per datum vs depth, three weight versions (final, nosf, true): ECCO's two terms and the total misfit
  4.  The ECCO mean term per bin set, and the offsets themselves, vs depth
  5.  (ref - obs)^2/sigma^2 per datum vs depth: analysis 03's 'true' lines on their own axis
  6.  Global mean cost per datum over depth ranges from the surface (0–100, 0–250, 0–500, 0–700, 0–2000 m)
  Cost vs time
  7.  Global mean cost per datum vs time  (factors removed = 'true' weight version)
  8.  Total cost vs time                  (final weights)
  Cost in space
  9.  Vertically integrated cost per geodesic bin
  10. Vertically integrated cost per datum per geodesic bin  (factors removed)
  11. Zonal mean cost per datum vs depth
  Distribution
  12. Histogram of per-datum cost
  Checks and variants
  13. Cost vs depth, data inside vs after the climatology's years
  14. ECCO anomaly term with own vs pooled (cost_profiles.F) bin means

Cost types:
  vs_clim    (prof_V - prof_Vclim)²    always
  vs_<NAME>  (prof_V - prof_Vestim)²   one per model: --model NAME=DIR (repeatable), e.g. --model V4r6=<dir>
             --model V5r1=<dir> gives vs_V4r6 and vs_V5r1. (--model-equivalents DIR, the older form, is one
             model named 'model': vs_model.)

Model-equivalent folders (--model-equivalents, --run-b) may hold either
  - ``<yearly file name>_model.nc``, one per yearly file; or
  - ``<packed file name>_model.nc``, one per model-ready (step 13) file in ``<run>/ecco_arrays/``, as
    ``ecco-insitu mds-to-nc`` (a model run) and ``ecco-insitu monthly-estim`` (approximate, from monthly
    means) write them. Their values are mapped back to the yearly files through the packed files'
    ``prof_yearly_file`` / ``prof_yearly_index``.
A yearly file with no model values for some profiles leaves those out of the model costs, and the count
is printed.

Split vs unsplit (per datum; w = weight, V = observation, Vref = reference):
  unsplit    w (V - Vref)²                       the mean misfit is not removed
  split      w (V - Vref - b)²,  b = mean(V) - mean(Vref) per (geodesic bin, depth), pooled
             over all obs classes, data with w > 0 (and, for model costs, Vref != 0):
             ECCO v4r6 cost_profiles.F's anomaly term. Costs are still tallied per obs class.
             ECCO's mean term, w_mean (mean(Vref) - mean(V))², w_mean = 1/max(s/n, s/9),
             s = mean(1/w), is pooled, so it is reported once per cost type (meta.json and
             the NetCDF attributes), not per obs class.
  split_own  as split, but b from this obs class only.
  Bias arrays (pooled and own) are written to the NetCDF.

Weight versions:
  final   γ × sf × (ΔV/σ)²  what ECCO sees
  nosf    γ × (ΔV/σ)²       spatial scaling removed
  true    (ΔV/σ)²           both factors removed ('per datum')
"""
import argparse
import datetime
import gzip
import json
import os
import re
import time as _time
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
plt.rcParams.update({'axes.grid': True, 'grid.alpha': 0.5, 'grid.linewidth': 0.6})
import matplotlib.colors as mcolors
import netCDF4
import numpy as np

import ecco_insitu.config as config_loader
import ecco_insitu.diagnostics.common as common

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
VARS = ('T', 'S')
WEIGHT_VERS = ('final', 'nosf', 'true')   # matches costs_compute.py KINDS
SPLIT_MODES = ('unsplit', 'split', 'split_own')
PROFILES_MEAN_INDSAMPLES = 9   # v4r6 data.profiles
# Which split the core figures show (decision 2026-10-29, see HANDOFF.md): 'own' = each obs class's own
# bin means (the team's per-class rule); 'pooled' = bin means over all obs classes, as cost_profiles.F.
# The other one is still computed and shown in analysis 14. Change here or with --split.
CORE_SPLIT = 'own'
# Depth bands for the per-depth maps of analyses 09 and 10 (decision 2026-10-29: bands, not all 97 levels;
# see HANDOFF.md). Upper edges in m; 'all' (the whole profile) is always added.
MAP_DEPTH_BANDS = (50, 100, 250, 500, 1000, 2000, 4000, None)
# Map viewer (report): sums of the cost per datum (true weights) and data counts per (time block, bin,
# level), for unsplit and both splits. Block k covers VIEWER_YEAR0 + k*VIEWER_BLOCK_YEARS ...
# (+ VIEWER_BLOCK_YEARS - 1); 1-year blocks since 2026-10-31 (was 5). Stored sparsely (non-empty cells).
VIEWER_YEAR0 = 1992
VIEWER_BLOCK_YEARS = 1
VIEWER_N_BLOCKS = 35     # 1992-2026
# Analysis 13: data inside vs after the climatology's years; read from the run's climatology file
# (its 'title', e.g. 'WOA23 1991-2020 ...'); this default is WOA23 decav91C0's
CLIM_YEARS = (1991, 2020)
PERIODS = ('in_clim_years', 'after_clim_years')
COST_TYPES  = ('vs_clim',)   # plus vs_<model name> per model given (run(models=...))

# Areas left out of the MODEL costs (not the climatology's, not analysis 02): profiles whose position falls in one of
# these Natural Earth marine areas. Decided 2026-11-08 for the team demo: ECCO V5r1's Black Sea is far too warm at
# depth (about 13.6 C at 1200 m against about 8.9 C observed) and alone gave 25 % of the CTD cost vs V5r1 (6 % of
# Argo's); V4r6 has no Black Sea at all, so leaving it out keeps the two models comparable. Set to () to keep them.
MODEL_EXCLUDED_AREAS = ('Black Sea', 'Sea of Azov', 'Sea of Marmara')
N_BINS   = 10242          # geodesic bin ids 1..10242; index 0 unused
N_DEPTHS = 97             # expected; actual depth array read from first file

# Analysis 06 depth ranges: upper bound in metres
DEPTH_RANGE_BOUNDS  = [100, 250, 500, 700, 2000]
DEPTH_RANGE_LABELS  = ['0–100 m', '0–250 m', '0–500 m', '0–700 m', '0–2000 m']
N_DEPTH_RANGES      = len(DEPTH_RANGE_BOUNDS)

# Analysis 11 latitude bands: 5° bands
LAT_EDGES    = np.linspace(-90, 90, 37).astype(np.float32)   # 36 bands
N_LAT_BANDS  = 36

# Analysis 12 histogram: log10(cost) bins
HIST_EDGES   = np.linspace(-4, 5, 181)   # 180 bins covering 10^-4 to 10^5
N_HIST_BINS  = len(HIST_EDGES) - 1

_FILL_9S = np.array([999, 9999, 99999, 999999, 9999999], dtype=np.float64)

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _is_fill_value(x):
    return ~np.isfinite(x) | (np.abs(x) >= 900)


def _is_fill_weight(w):
    a = np.abs(w)
    return ~np.isfinite(w) | (a >= 1e30) | np.isin(a, _FILL_9S)


def _read(v, name, dtype=np.float64):
    if name not in v:
        return None
    x = v[name][:]
    x = np.ma.filled(np.ma.asarray(x, dtype=dtype), np.nan) if dtype == np.float64 else np.asarray(x, dtype=dtype)
    return x


def _lat_band_idx(lat):
    """Map latitudes to band index 0..N_LAT_BANDS-1."""
    return np.clip(np.searchsorted(LAT_EDGES[1:-1], lat), 0, N_LAT_BANDS - 1).astype(np.int32)


def _yyyymm(ymd):
    """YYYYMMDD integer array → YYYYMM integer array."""
    return (np.asarray(ymd, dtype=np.int64) // 100).astype(np.int32)

# ---------------------------------------------------------------------------
# File loading
# ---------------------------------------------------------------------------

class EstimIndex:
    """Model equivalents for the yearly files of a run, from a folder of ``*_model.nc`` files (see the module
    description): per-yearly files are used directly; per-packed files are mapped back to the yearly files
    through ``<run>/ecco_arrays``."""

    def __init__(self, estim_dir, run_dir):
        self.dir = Path(estim_dir)
        self.map = {}                    # yearly file name -> list of (model file, packed rows, yearly rows)
        arrays = common.run_root(run_dir) / 'ecco_arrays'
        if not arrays.is_dir():
            return
        import json
        for packed in sorted(arrays.glob('*.nc')):
            mf = self.dir / (packed.stem + '_model.nc')
            if not mf.exists():
                continue
            with netCDF4.Dataset(packed) as ds:
                ds.set_auto_mask(False)
                names = json.loads(ds.getncattr('yearly_files'))
                fi = np.asarray(ds['prof_yearly_file'][:], np.int64)
                ix = np.asarray(ds['prof_yearly_index'][:], np.int64)
            for k, name in enumerate(names):
                rows = np.nonzero(fi == k)[0]
                self.map.setdefault(name, []).append((mf, rows, ix[rows]))

    def get(self, yearly_path, n, n_depth):
        """{V: (n, n_depth) model values, NaN where none} for one yearly file, or None if there are none."""
        own = self.dir / (Path(yearly_path).stem + '_model.nc')
        if own.exists():
            out = {}
            with netCDF4.Dataset(own) as ds:
                ds.set_auto_mask(False)
                for V in VARS:
                    out[V] = _read(ds.variables, f'prof_{V}estim')
            return out
        parts = self.map.get(Path(yearly_path).name)
        if not parts:
            return None
        out = {V: np.full((n, n_depth), np.nan) for V in VARS}
        for mf, rows, yrows in parts:
            with netCDF4.Dataset(mf) as ds:
                ds.set_auto_mask(False)
                for V in VARS:
                    if f'prof_{V}estim' in ds.variables:
                        lo, hi = rows.min(), rows.max() + 1          # read one block, then pick the rows
                        out[V][yrows] = np.asarray(ds[f'prof_{V}estim'][lo:hi], float)[rows - lo]
        return out


def _load_file(path, estim_path=None, estim_index=None):
    """Load arrays from one profile NetCDF.  Returns a dict or None on error.

    Model equivalents come from ``estim_index`` (an :class:`EstimIndex`) if given, else from
    ``estim_path``, else from ``prof_Vestim`` in the file itself."""
    out = {}
    try:
        with netCDF4.Dataset(path) as ds:
            ds.set_auto_mask(False)
            v = ds.variables
            n = ds.dimensions['iPROF'].size
            if n == 0:
                return None
            out['depth']     = _read(v, 'prof_depth', np.float32)
            out['lat']       = _read(v, 'prof_lat')
            out['lon']       = _read(v, 'prof_lon')
            out['ymd']       = _read(v, 'prof_YYYYMMDD', np.int32)
            out['bin_a']     = _read(v, 'prof_bin_id_a', np.int32)
            out['gamma']     = _read(v, 'prof_area_gamma')
            for V in VARS:
                out[f'val_{V}']   = _read(v, f'prof_{V}')
                out[f'clim_{V}']  = _read(v, f'prof_{V}clim')
                out[f'w_{V}']     = _read(v, f'prof_{V}weight')
                out[f'sf_{V}']    = _read(v, f'prof_{V}spatial_scaling_factor')
                # model equivalents embedded in the data file
                out[f'estim_{V}'] = _read(v, f'prof_{V}estim')
        if estim_index is not None:
            nd = out['depth'].size if out['depth'] is not None else 0
            e = estim_index.get(path, n, nd)
            if e is not None:
                for V in VARS:
                    if e[V] is not None:
                        out[f'estim_{V}'] = e[V]
        elif estim_path and Path(estim_path).exists():
            with netCDF4.Dataset(estim_path) as ds:
                ds.set_auto_mask(False)
                for V in VARS:
                    e = _read(ds.variables, f'prof_{V}estim')
                    if e is not None:
                        out[f'estim_{V}'] = e
    except Exception as exc:
        print(f'  [warn] {Path(path).name}: {exc}')
        return None
    # defaults for missing optional arrays
    if out.get('gamma') is None:
        out['gamma'] = np.ones(n)
    for V in VARS:
        if out[f'sf_{V}'] is None:
            out[f'sf_{V}'] = np.ones(n)
        # treat -9999 sentinel as missing model value
        if out[f'estim_{V}'] is not None:
            out[f'estim_{V}'] = np.where(out[f'estim_{V}'] == -9999, np.nan, out[f'estim_{V}'])
    out['n'] = n
    return out


def _weight_versions(w, sf, gamma):
    """Return dict of three weight-version arrays from the final weight w."""
    sf_ok    = np.where(np.isfinite(sf) & (sf > 0), sf, 1.0)
    gamma_ok = np.where(np.isfinite(gamma) & (gamma > 0), gamma, 1.0)
    return {
        'final': w,
        'nosf':  w / sf_ok[:, None],
        'true':  w / (gamma_ok[:, None] * sf_ok[:, None]),
    }

# ---------------------------------------------------------------------------
# Accumulators
# ---------------------------------------------------------------------------

def _new_acc(n_depths):
    """Fresh accumulator dict for one (source, cost_type) pass."""
    acc = {
        # --- analysis 02: T/S vs depth (no cost) ---
        'a02_T_sum':   np.zeros(n_depths),
        'a02_T_count': np.zeros(n_depths, dtype=np.int64),
        'a02_S_sum':   np.zeros(n_depths),
        'a02_S_count': np.zeros(n_depths, dtype=np.int64),
        # observations (weight > 0) per (month, level), for the time-depth count grid; month = YYYYMM - 199201
        'tdc_T': defaultdict(lambda: np.zeros(n_depths, dtype=np.int64)),
        'tdc_S': defaultdict(lambda: np.zeros(n_depths, dtype=np.int64)),
        # --- bias accumulators for split cost, shape (N_BINS+1, n_depths) ---
        'bias_sum_T':   np.zeros((N_BINS + 1, n_depths)),
        'bias_sum_S':   np.zeros((N_BINS + 1, n_depths)),
        'bias_count_T': np.zeros((N_BINS + 1, n_depths), dtype=np.int64),
        'bias_count_S': np.zeros((N_BINS + 1, n_depths), dtype=np.int64),
        # --- per-class sums for the split's mean term: mean(V), mean(Vref), mean(1/w) per (bin, depth) ---
        'own_pooled': _new_pooled(n_depths),
        # --- map viewer: {(V, part): sum and count arrays (N_BLOCKS, N_BINS+1, n_depths)}, created lazily ---
        'viewer': {},
    }
    # cost analyses: a03..a13, per variable, per weight version, per split mode
    for V in VARS:
        for sp in SPLIT_MODES:
            for wv in WEIGHT_VERS:
                k = (V, sp, wv)
                # a03: mean cost vs depth   (n_depths,)
                acc[('a03', *k, 'sum')]   = np.zeros(n_depths)
                acc[('a03', *k, 'count')] = np.zeros(n_depths, dtype=np.int64)
                # a07: mean cost per datum vs time  (YYYYMM → running total)
                acc[('a07', *k, 'sum')]   = defaultdict(float)
                acc[('a07', *k, 'count')] = defaultdict(int)
                # a09: integrated cost per bin  (N_BINS+1,)
                acc[('a09', *k, 'sum')]   = np.zeros(N_BINS + 1)
                acc[('a09', *k, 'count')] = np.zeros(N_BINS + 1, dtype=np.int64)
                # a09 per depth band: (N_BANDS, N_BINS+1) sums, point and profile counts
                acc[('a09b', *k, 'sum')]   = np.zeros((len(MAP_DEPTH_BANDS), N_BINS + 1))
                acc[('a09b', *k, 'count')] = np.zeros((len(MAP_DEPTH_BANDS), N_BINS + 1), dtype=np.int64)
                acc[('a09b', *k, 'nprof')] = np.zeros((len(MAP_DEPTH_BANDS), N_BINS + 1), dtype=np.int64)
                # a09 thickness-weighted: per profile sum_k c_k dz_k / sum_k dz_k (non-empty k), summed per bin
                acc[('a09tw', *k, 'sum')]   = np.zeros(N_BINS + 1)
                acc[('a09tw', *k, 'count')] = np.zeros(N_BINS + 1, dtype=np.int64)
                # a11: zonal mean cost vs depth  (N_LAT_BANDS, n_depths)
                acc[('a11', *k, 'sum')]   = np.zeros((N_LAT_BANDS, n_depths))
                acc[('a11', *k, 'count')] = np.zeros((N_LAT_BANDS, n_depths), dtype=np.int64)
                # a12: histogram of log10 cost  (N_HIST_BINS,)
                acc[('a12', *k, 'hist')]  = np.zeros(N_HIST_BINS)
                # a13: cost vs depth, by period relative to the climatology's years
                for pe in PERIODS:
                    acc[('a13', *k, pe, 'sum')]   = np.zeros(n_depths)
                    acc[('a13', *k, pe, 'count')] = np.zeros(n_depths, dtype=np.int64)
    return acc


def _new_pooled(n_depths):
    """Sums per (bin, depth) of data, reference and 1/weight (one per weight version: 'invw' is the final
    weight, as cost_profiles.F) and the data count; for the bin means and the split's mean term."""
    def z():
        return np.zeros((N_BINS + 1, n_depths))
    return {V: {'d': z(), 'm': z(), 'invw': z(), 'invw_nosf': z(), 'invw_true': z(),
                'n': np.zeros((N_BINS + 1, n_depths), np.int64)} for V in VARS}


def _add_pooled(p, flat, val, ref, w, okb, sf, gamma):
    """Add data ``okb`` of one file to the (bin, depth) sums ``p`` (see _new_pooled)."""
    wv = _weight_versions(w, sf, gamma)
    np.add.at(p['d'].ravel(),         flat, val[okb])
    np.add.at(p['m'].ravel(),         flat, ref[okb])
    np.add.at(p['invw'].ravel(),      flat, 1.0 / w[okb])
    np.add.at(p['invw_nosf'].ravel(), flat, 1.0 / wv['nosf'][okb])
    np.add.at(p['invw_true'].ravel(), flat, 1.0 / wv['true'][okb])
    np.add.at(p['n'].ravel(),         flat, 1)


def _pooled_stats(pooled, indsamples=PROFILES_MEAN_INDSAMPLES):
    """Bin means and ECCO's mean term from pooled sums, as cost_profiles.F (and ``model-cost``).

    b = d_mean - m_mean (the time-mean misfit, NaN where undefined); mean term
    sum of w_mean * (m_mean - d_mean)^2 with w_mean = 1 / max(s/n, s/indsamples), s = mean(1/w).
    """
    out = {}
    for V, p in pooled.items():
        n = p['n']
        with np.errstate(invalid='ignore', divide='ignore'):
            dmean = np.where(n > 0, p['d'] / n, 0.0)
            mmean = np.where(n > 0, p['m'] / n, 0.0)
            s = np.where(n > 0, p['invw'] / n, 0.0)
            sig2 = np.maximum(s / np.where(n > 0, n, 1), s / indsamples)
            wmean = np.where((n > 0) & (sig2 != 0), 1.0 / np.where(sig2 != 0, sig2, 1), 0.0)
        sel = (wmean > 0) & (dmean != 0) & (mmean != 0)
        out[V] = {
            'bias': np.where((n > 0) & (dmean != 0), dmean - mmean, np.nan),
            'count': n, 'wmean': wmean,
            'mean_cost': float(np.sum(wmean[sel] * (mmean[sel] - dmean[sel]) ** 2)),
            'mean_count': int(sel.sum()),
        }
    return out


def _mean_term(p, wv='final', indsamples=PROFILES_MEAN_INDSAMPLES):
    """The split's mean term from (bin, depth) sums of one set of data (see _pooled_stats), as in
    cost_profiles.F: J_m(i, k) = w_mean (mean(Vref) - mean(V))^2 for geodesic bin i and level k, with the
    bin weight w_mean = 1 / max(s/n, s/indsamples), s = mean(1/w) over the bin's data, w being weight
    version ``wv`` of each datum. Returns the cost per (bin, level), the data count, the mean over bins at
    each level ('per_depth') and the number of bins with a value ('nbins')."""
    n = p['n']
    with np.errstate(invalid='ignore', divide='ignore'):
        dmean = np.where(n > 0, p['d'] / n, np.nan)
        mmean = np.where(n > 0, p['m'] / n, np.nan)
        s = np.where(n > 0, p['invw' if wv == 'final' else f'invw_{wv}'] / n, np.nan)
        sig2 = np.maximum(s / np.where(n > 0, n, 1), s / indsamples)
        wmean = np.where((n > 0) & (sig2 > 0), 1.0 / sig2, np.nan)
        cost = wmean * (mmean - dmean) ** 2
    cost[0] = np.nan                                     # bin 0 = no bin
    has = np.isfinite(cost)
    with np.errstate(invalid='ignore'):
        per_depth = np.where(has.any(axis=0), np.nansum(np.where(has, cost, 0), axis=0) / has.sum(axis=0), np.nan)
    return {'cost': cost, 'count': n, 'per_depth': per_depth, 'nbins': has.sum(axis=0)}


def mean_term_per_datum(mt, count):
    """The ECCO mean term on the per-datum scale of a depth level: the summed mean term of the level's bin sets
    divided by the level's number of split data (``count``: the data in a bin set, i.e. with a geodesic bin and an
    offset; the same data the anomaly term is averaged over), sum_B J_m(B) / |D_k| (not the mean over bin sets,
    which is larger by the mean number of data per bin set). On this scale, anomaly term + mean term = ECCO's cost
    per datum of the level, exactly."""
    cost = np.asarray(mt['cost'], float)
    with np.errstate(invalid='ignore', divide='ignore'):
        tot = np.nansum(cost, axis=0)
        c = np.asarray(count, float)
        return np.where((c > 0) & np.isfinite(cost).any(axis=0), tot / np.where(c > 0, c, 1), np.nan)


def offset_n_per_datum(mt, n_bin, count, indsamples=PROFILES_MEAN_INDSAMPLES):
    """The offset counted once per datum, on the per-datum scale of a depth level: sum_B n_B b_B^2 / s_B over the
    level's bin sets, divided by the level's split data ``count``. It is ECCO's mean term without the cap,
    J_m(B) n_B / min(n_B, indsamples), so it needs the true-weight mean term (w_B = min(n, N) / s). With
    true weights, anomaly term + this = the total misfit up to the cross term and the two means of sigma
    (cost chapter, Section 7); it measures how large the mean error is, the ECCO mean term how much it
    counts in ECCO's cost. ``n_bin``: data per (bin, level), with or without the row of bin 0 (no bin)."""
    cost = np.asarray(mt['cost'], float)
    n = np.asarray(n_bin, float)
    n = n[n.shape[0] - cost.shape[0]:]                 # drop bin 0 where ``cost`` has no row for it (loaded results)
    with np.errstate(invalid='ignore', divide='ignore'):
        o = np.where(n > 0, cost * n / np.minimum(n, indsamples), np.nan)
        c = np.asarray(count, float)
        return np.where((c > 0) & np.isfinite(o).any(axis=0), np.nansum(o, axis=0) / np.where(c > 0, c, 1), np.nan)


def _layer_thickness(depth):
    """Thickness (m) of the layer around each depth level: edges at the surface, the midpoints between
    levels, and half a spacing below the deepest level."""
    d = np.asarray(depth, float)
    edges = np.concatenate([[0.0], (d[1:] + d[:-1]) / 2, [d[-1] + (d[-1] - d[-2]) / 2]])
    return np.diff(edges)


def clim_years(run_dir):
    """(first, last) year of the climatology the run used, from the first 'YYYY-YYYY' in its file's
    title; ``CLIM_YEARS`` if the file or the years can't be found."""
    import re
    import yaml
    cfg = common.run_root(run_dir) / 'documentation' / 'run_config.yaml'
    try:
        path = (yaml.safe_load(cfg.read_text()) or {})['paths']['climatology_file']
        with netCDF4.Dataset(path) as ds:
            m = re.search(r'(\d{4})\s*[-–]\s*(\d{4})', getattr(ds, 'title', ''))
        return (int(m.group(1)), int(m.group(2))) if m else CLIM_YEARS
    except (OSError, KeyError, TypeError):
        return CLIM_YEARS


def _band_index(depth):
    """Index into MAP_DEPTH_BANDS for each depth level."""
    edges = [b if b is not None else np.inf for b in MAP_DEPTH_BANDS]
    return np.searchsorted(edges, np.asarray(depth, float), side='left')


def map_band_labels():
    """Labels of MAP_DEPTH_BANDS, e.g. '0-50 m', ..., '4000 m and deeper'."""
    out, lo = [], 0
    for hi in MAP_DEPTH_BANDS:
        out.append(f'{lo}–{hi} m' if hi is not None else f'{lo} m and deeper')
        lo = hi
    return out


def _add_costs(acc, V, mode, mf, ok, w, sf, gamma, ym, bi_safe, lb, dz, band=None):
    """Add one file's costs (misfit ``mf`` at data ``ok``) to every analysis, for each weight version."""
    weights = _weight_versions(w, sf, gamma)
    if band is None:
        band = _band_index(np.cumsum(dz) - dz / 2)
    yr = ym // 100
    in_clim = (yr >= CLIM_YEARS[0]) & (yr <= CLIM_YEARS[1])
    period_ok = {'in_clim_years': ok & in_clim[:, None], 'after_clim_years': ok & (yr > CLIM_YEARS[1])[:, None]}
    dz_ok = np.where(ok, dz[None, :], 0.0)
    dz_tot = dz_ok.sum(axis=1)
    has = dz_tot > 0
    rows_ok, cols_ok = np.where(ok)
    n_d = mf.shape[1]
    for wv in WEIGHT_VERS:
        c2d = np.where(ok, mf, 0.0) ** 2 * weights[wv]
        k = (V, mode, wv)
        np.add.at(acc[('a03', *k, 'sum')],   cols_ok, c2d[ok])
        np.add.at(acc[('a03', *k, 'count')], cols_ok, 1)
        for pe, okp in period_ok.items():
            cols_p = np.where(okp)[1]
            np.add.at(acc[('a13', *k, pe, 'sum')],   cols_p, c2d[okp])
            np.add.at(acc[('a13', *k, pe, 'count')], cols_p, 1)
        c_per_prof = np.where(ok, c2d, 0.0).sum(axis=1)
        n_per_prof = ok.sum(axis=1).astype(np.int64)
        for i in np.nonzero(n_per_prof)[0]:
            ymv = int(ym[i])
            acc[('a07', *k, 'sum')][ymv]   += float(c_per_prof[i])
            acc[('a07', *k, 'count')][ymv] += int(n_per_prof[i])
        np.add.at(acc[('a09', *k, 'sum')],   bi_safe, c_per_prof)
        np.add.at(acc[('a09', *k, 'count')], bi_safe, n_per_prof)
        for j in range(len(MAP_DEPTH_BANDS)):
            okj = ok & (band == j)[None, :]
            nj = okj.sum(axis=1)
            if nj.any():
                np.add.at(acc[('a09b', *k, 'sum')][j],   bi_safe, np.where(okj, c2d, 0.0).sum(axis=1))
                np.add.at(acc[('a09b', *k, 'count')][j], bi_safe, nj)
                np.add.at(acc[('a09b', *k, 'nprof')][j], bi_safe, (nj > 0).astype(np.int64))
        tw = (np.where(ok, c2d, 0.0) * dz_ok).sum(axis=1)[has] / dz_tot[has]
        np.add.at(acc[('a09tw', *k, 'sum')],   bi_safe[has], tw)
        np.add.at(acc[('a09tw', *k, 'count')], bi_safe[has], 1)
        if rows_ok.size:
            flat_idx = lb[rows_ok] * n_d + cols_ok
            np.add.at(acc[('a11', *k, 'sum')].ravel(),   flat_idx, c2d[ok])
            np.add.at(acc[('a11', *k, 'count')].ravel(), flat_idx, 1)
        pos = c2d[ok & (c2d > 0)]
        if pos.size:
            hist, _ = np.histogram(np.log10(pos), bins=HIST_EDGES)
            acc[('a12', *k, 'hist')] += hist


def _add_viewer(acc, V, part, mf, ok, w, sf, gamma, ym, bi_safe):
    """Sum of the cost per datum ((misfit/sigma)^2, true weights) and data count per (time block, bin,
    level), for the report's map viewer. Kept sparse: per file, the unique (block, bin, level) cells and
    their sums are appended; _viewer_reduce merges them."""
    key = (V, part)
    nd = mf.shape[1]
    blk = np.clip((ym // 100 - VIEWER_YEAR0) // VIEWER_BLOCK_YEARS, 0, VIEWER_N_BLOCKS - 1)
    c = np.where(ok, mf, 0.0) ** 2 * _weight_versions(w, sf, gamma)['true']
    rows, cols = np.where(ok)
    if not rows.size:
        return
    flat = (blk[rows].astype(np.int64) * (N_BINS + 1) + bi_safe[rows]) * nd + cols
    u, inv = np.unique(flat, return_inverse=True)
    v = acc['viewer'].setdefault(key, {'keys': [], 'sum': [], 'n': [], 'nd': nd})
    v['keys'].append(u)
    v['sum'].append(np.bincount(inv, weights=c[rows, cols], minlength=len(u)))
    v['n'].append(np.bincount(inv, minlength=len(u)).astype(np.int64))
    if part == 'unsplit':
        # bias diagnostic: the signed misfit V - Vref (not a cost term), summed per cell; and the normalized
        # misfit (V - Vref)/sigma (true weights: 1/sigma = sqrt(w_true)), summed per cell
        v.setdefault('mis', []).append(np.bincount(inv, weights=mf[rows, cols], minlength=len(u)))
        wt = np.maximum(_weight_versions(w, sf, gamma)['true'], 0)
        nm = mf * np.sqrt(wt)
        v.setdefault('nmis', []).append(np.bincount(inv, weights=nm[rows, cols], minlength=len(u)))
        # the assumed error sigma = 1/sqrt(w_true), summed per cell (its mean per bin can be mapped)
        sig = np.where(wt > 0, 1 / np.sqrt(np.where(wt > 0, wt, 1)), 0.0)
        v.setdefault('sig', []).append(np.bincount(inv, weights=sig[rows, cols], minlength=len(u)))
    if sum(len(k) for k in v['keys']) > 20_000_000:
        _viewer_reduce(v)


def _viewer_reduce(v):
    """Merge the appended (cell, sum, count) chunks of one viewer array into one sorted chunk."""
    if len(v['keys']) <= 1:
        return v
    k = np.concatenate(v['keys']); s = np.concatenate(v['sum']); n = np.concatenate(v['n'])
    u, inv = np.unique(k, return_inverse=True)
    v['keys'] = [u]
    v['sum'] = [np.bincount(inv, weights=s, minlength=len(u))]
    v['n'] = [np.bincount(inv, weights=n, minlength=len(u)).astype(np.int64)]
    for k2 in ('mis', 'nmis', 'sig'):
        if v.get(k2):
            v[k2] = [np.bincount(inv, weights=np.concatenate(v[k2]), minlength=len(u))]
    return v


_EXCL_GEOM = []


def _in_excluded_area(lon, lat):
    """True for positions inside MODEL_EXCLUDED_AREAS (Natural Earth 10 m marine areas)."""
    if not MODEL_EXCLUDED_AREAS:
        return np.zeros(len(lon), bool)
    if not _EXCL_GEOM:
        import cartopy.io.shapereader as shpreader
        import shapely
        recs = shpreader.Reader(shpreader.natural_earth(resolution='10m', category='physical',
                                                        name='geography_marine_polys')).records()
        want = {a.lower() for a in MODEL_EXCLUDED_AREAS}
        geoms = [r.geometry for r in recs if str(r.attributes['name']).strip().lower() in want]
        _EXCL_GEOM.append(shapely.union_all(geoms) if geoms else None)
    g = _EXCL_GEOM[0]
    if g is None:
        return np.zeros(len(lon), bool)
    import shapely
    lo = np.where(lon > 180, lon - 360, lon)
    ok = np.isfinite(lo) & np.isfinite(lat)
    out = np.zeros(len(lon), bool)
    out[ok] = shapely.contains_xy(g, lo[ok], lat[ok])
    return out


def _accumulate_file(acc, fd, cost_type, pass_, biases=None, pooled=None):
    """Add one file to the accumulators of one cost type.

    ``pass_ = 'unsplit'``: unsplit costs, analysis 02, the class's own bias sums, and (if given) the
    ``pooled`` sums over all obs classes. ``pass_ = 'split'``: the split costs, one per entry of
    ``biases`` ({split mode: {V: (N_BINS+1, n_depths) bias, NaN where undefined}}).
    """
    n = fd['n']
    bin_a = fd['bin_a'] if fd.get('bin_a') is not None else np.zeros(n, dtype=np.int32)
    valid_bin = (bin_a >= 1) & (bin_a <= N_BINS)
    bi_safe = np.clip(bin_a, 0, N_BINS).astype(np.int32)
    ym = _yyyymm(fd['ymd'])
    lb = _lat_band_idx(fd['lat'])
    dz = _layer_thickness(fd['depth'])
    band = _band_index(fd['depth'])

    for V in VARS:
        val, w, sf = fd[f'val_{V}'], fd[f'w_{V}'], fd[f'sf_{V}']
        if val is None or fd[f'clim_{V}'] is None or w is None:
            continue
        if pass_ == 'unsplit':
            # analysis 02: observations only, the same for every cost type
            obs = ~_is_fill_value(val) & ~_is_fill_weight(w) & (w > 0)
            cols = np.where(obs)[1]
            np.add.at(acc[f'a02_{V}_sum'],   cols, val[obs])
            np.add.at(acc[f'a02_{V}_count'], cols, 1)
            rows_o = np.where(obs)[0]; ymo = _yyyymm(fd['ymd'])[rows_o]
            for m in np.unique(ymo):
                np.add.at(acc[f'tdc_{V}'][int(m)], cols[ymo == m], 1)
        if cost_type == 'vs_clim':
            ref = fd[f'clim_{V}']
        else:
            ref = (fd.get('estims') or {}).get(cost_type[3:], {}).get(V)   # the model named in vs_<name>
            if ref is None:
                continue
        ok = ~_is_fill_value(val) & ~_is_fill_value(ref) & ~_is_fill_weight(w) & (w > 0)
        if cost_type != 'vs_clim':
            ok &= ref != 0          # the model's "no value" (cost_profiles.F mask)
            if fd.get('excluded') is None:
                fd['excluded'] = _in_excluded_area(fd['lon'], fd['lat'])
            ok &= ~fd['excluded'][:, None]      # MODEL_EXCLUDED_AREAS (the Black Sea: see there)
        mf = val - ref

        if pass_ == 'unsplit':
            okb = ok & valid_bin[:, None]
            rows, cols = np.where(okb)
            flat = bi_safe[rows] * mf.shape[1] + cols
            np.add.at(acc[f'bias_sum_{V}'].ravel(),   flat, mf[okb])
            np.add.at(acc[f'bias_count_{V}'].ravel(), flat, 1)
            _add_pooled(acc['own_pooled'][V], flat, val, ref, w, okb, sf, fd['gamma'])
            if pooled is not None:
                _add_pooled(pooled[V], flat, val, ref, w, okb, sf, fd['gamma'])
            _add_costs(acc, V, 'unsplit', mf, ok, w, sf, fd['gamma'], ym, bi_safe, lb, dz, band)
            _add_viewer(acc, V, 'unsplit', mf, ok & valid_bin[:, None], w, sf, fd['gamma'], ym, bi_safe)
        else:
            for mode, bias in biases.items():
                b = bias[V][bi_safe]                     # (n_prof, n_depths); bin 0 has no mean
                okm = ok & valid_bin[:, None] & np.isfinite(b)
                _add_costs(acc, V, mode, mf - np.where(okm, b, 0.0), okm, w, sf, fd['gamma'],
                           ym, bi_safe, lb, dz, band)
                if mode in ('split_own', 'split'):
                    _add_viewer(acc, V, mode, mf - np.where(okm, b, 0.0), okm, w, sf, fd['gamma'], ym, bi_safe)


# ---------------------------------------------------------------------------
# Finalization
# ---------------------------------------------------------------------------

def _finalize(acc, depth):
    """Convert running sums to means / normalized quantities.  Returns results dict."""
    n_d = len(depth)
    res = {'depth': depth}

    # time-depth counts: (month, level) arrays over the months that have data
    res['tdc'] = {}
    for V in VARS:
        d = acc.get(f'tdc_{V}') or {}
        months = sorted(d)
        res['tdc'][V] = {'yyyymm': np.array(months, np.int32),
                         'count': np.array([d[m] for m in months], np.int64).reshape(len(months), n_d)}

    # analysis 02
    res['a02'] = {}
    for V in VARS:
        s = acc[f'a02_{V}_sum']
        c = acc[f'a02_{V}_count']
        with np.errstate(invalid='ignore'):
            res['a02'][V] = {'mean': np.where(c > 0, s / c, np.nan), 'count': c.copy()}

    # biases (for documentation)
    res['bias'] = {}
    for V in VARS:
        s = acc[f'bias_sum_{V}']
        c = acc[f'bias_count_{V}']
        with np.errstate(invalid='ignore'):
            res['bias'][V] = np.where(c > 0, s / c, np.nan)   # (N_BINS+1, n_depths)
        res[f'bias_count_{V}'] = c

    res['viewer'] = {key: _viewer_reduce(v) for key, v in acc['viewer'].items()}

    # the split's mean term per (bin, depth), with this class's own bin means (see _mean_term)
    res['meanterm'] = {(V, wv): _mean_term(acc['own_pooled'][V], wv) for V in VARS for wv in WEIGHT_VERS}

    # analyses 03–13
    for V in VARS:
        for sp in SPLIT_MODES:
            for wv in WEIGHT_VERS:
                k = (V, sp, wv)
                # a03: mean cost vs depth
                s = acc[('a03', *k, 'sum')]
                c = acc[('a03', *k, 'count')]
                with np.errstate(invalid='ignore'):
                    res[('a03', *k)] = {'mean': np.where(c > 0, s / c, np.nan), 'count': c.copy()}

                # a07: mean cost per datum vs time
                ym_d = acc[('a07', *k, 'sum')]
                cn_d = acc[('a07', *k, 'count')]
                yms = sorted(ym_d.keys())
                with np.errstate(invalid='ignore'):
                    a07_vals = np.array([ym_d[y] / cn_d[y] if cn_d[y] > 0 else np.nan for y in yms])
                res[('a07', *k)] = {'yyyymm': np.array(yms, dtype=np.int32),
                                    'mean_per_datum': a07_vals,
                                    'count': np.array([cn_d[y] for y in yms], dtype=np.int64)}

                # a08: total cost vs time (same accumulators as a07 — see comment below)
                # a08 accumulates the same sum and count, but is reported as total cost
                # (not normalised by count); same dict for sum
                res[('a08', *k)] = {'yyyymm': np.array(yms, dtype=np.int32),
                                    'total': np.array([ym_d[y] for y in yms]),
                                    'count': np.array([cn_d[y] for y in yms], dtype=np.int64)}

                # a09: integrated cost per bin
                s5 = acc[('a09', *k, 'sum')]
                c5 = acc[('a09', *k, 'count')]
                with np.errstate(invalid='ignore'):
                    res[('a09', *k)] = {
                        'total':     np.where(c5[1:] > 0, s5[1:], np.nan),    # bins 1..N_BINS; NaN if empty
                        'per_datum': np.where(c5[1:] > 0, s5[1:] / c5[1:], np.nan),
                        'count':     c5[1:].copy().astype(np.int64),
                    }
                sb, cb, pb = (acc[('a09b', *k, x)] for x in ('sum', 'count', 'nprof'))
                with np.errstate(invalid='ignore', divide='ignore'):
                    res[('a09b', *k)] = {'total': np.where(cb[:, 1:] > 0, sb[:, 1:], np.nan),
                                         'per_datum': np.where(cb[:, 1:] > 0, sb[:, 1:] / cb[:, 1:], np.nan),
                                         'count': cb[:, 1:].copy(), 'nprof': pb[:, 1:].copy()}
                st = acc[('a09tw', *k, 'sum')]
                ct_ = acc[('a09tw', *k, 'count')]
                res[('a09tw', *k)] = {'total': np.where(ct_[1:] > 0, st[1:], np.nan),
                                      'count': ct_[1:].copy().astype(np.int64)}

                # a11: zonal mean cost vs depth
                s7 = acc[('a11', *k, 'sum')]
                c7 = acc[('a11', *k, 'count')]
                with np.errstate(invalid='ignore'):
                    res[('a11', *k)] = {'mean': np.where(c7 > 0, s7 / c7, np.nan), 'count': c7.copy()}

                # a12: histogram
                res[('a12', *k)] = acc[('a12', *k, 'hist')].copy()

                # a05: same as a03 (cost per datum vs depth) — referenced from a03 with 'true'
                # (no separate accumulator; figure will use a03 'true')

                # a06: depth-range summaries from a03
                a03_mean = res[('a03', *k)]['mean']
                a03_cnt  = res[('a03', *k)]['count']
                depth_ranges = []
                for bound in DEPTH_RANGE_BOUNDS:
                    mask = depth <= bound
                    n_pts = a03_cnt[mask].sum()
                    if n_pts > 0:
                        val = np.nansum(a03_mean[mask] * a03_cnt[mask]) / n_pts
                    else:
                        val = np.nan
                    depth_ranges.append(val)
                res[('a06', *k)] = np.array(depth_ranges)

                # a13: cost vs depth by period, and its 0-2000 m mean
                for pe in PERIODS:
                    s11 = acc[('a13', *k, pe, 'sum')]
                    c11 = acc[('a13', *k, pe, 'count')]
                    top = depth <= DEPTH_RANGE_BOUNDS[-1]
                    with np.errstate(invalid='ignore'):
                        res[('a13', *k, pe)] = {
                            'mean': np.where(c11 > 0, s11 / c11, np.nan), 'count': c11.copy(),
                            'mean_0_2000': s11[top].sum() / c11[top].sum() if c11[top].sum() else np.nan}

    return res

# ---------------------------------------------------------------------------
# NetCDF writer
# ---------------------------------------------------------------------------

def _write_nc(res, source, run_ts, path, cost_types_used, pooled_sources=None):
    """Write all analysis results to a NetCDF file."""
    depth   = res['depth']
    n_d     = len(depth)
    # collect all yyyymm keys across all (V, sp, wv, cost_type)
    all_ym = set()
    for k in res:
        if isinstance(k, tuple) and k[0] == 'a07':
            all_ym.update(res[k]['yyyymm'].tolist())
    months = np.array(sorted(all_ym), dtype=np.int32)

    path.parent.mkdir(parents=True, exist_ok=True)
    with netCDF4.Dataset(path, 'w') as nc:
        nc.setncatts({
            'source': source, 'run_ts': run_ts,
            'split_method': 'cost_profiles_F_pooled_bin_mean',
            'split_note': (
                'unsplit = w*(V-Vref)^2. split = w*(V-Vref-b)^2 with b = mean(V) - mean(Vref) per '
                '(geodesic bin, depth) pooled over all obs classes in split_pooled_over, as ECCO '
                'cost_profiles.F (the anomaly term). split_own = the same with b from this obs class '
                'only. ECCO\'s mean term w_mean*(mean(Vref)-mean(V))^2 is in the attributes '
                'ecco_mean_term_<V> (pooled, not per obs class). Bias arrays are in this file.'
            ),
            'split_pooled_over': ', '.join(pooled_sources or [source]),
            'profiles_mean_indsamples': PROFILES_MEAN_INDSAMPLES,
            'a13_clim_years': f'{CLIM_YEARS[0]}-{CLIM_YEARS[1]}',
            'weight_versions': 'final = gamma*sf*(dV/sigma)^2; nosf = gamma*(dV/sigma)^2; true = (dV/sigma)^2',
            'cost_types_used': ', '.join(cost_types_used),
            'created': datetime.datetime.now().isoformat(timespec='seconds'),
        })
        nc.createDimension('depth',        n_d)
        nc.createDimension('month',        len(months))
        nc.createDimension('bin_a',        N_BINS)
        nc.createDimension('lat_band',     N_LAT_BANDS)
        nc.createDimension('depth_range',  N_DEPTH_RANGES)
        nc.createDimension('hist_edge',    len(HIST_EDGES))
        nc.createDimension('hist_bin',     N_HIST_BINS)
        nc.createDimension('bias_bin_a',   N_BINS + 1)
        nc.createDimension('map_band',     len(MAP_DEPTH_BANDS))

        def cv(name, data, dims, dtype='f4', **attrs):
            kw = dict(zlib=True, complevel=4)
            if dtype in ('f4', 'f8'):
                kw['fill_value'] = np.nan
            x = nc.createVariable(name, dtype, dims, **kw)
            x[:] = data
            x.setncatts(attrs)

        cv('depth_m',        depth, ('depth',),       'f4', units='m', long_name='depth level')
        cv('yyyymm',         months, ('month',),      'i4', long_name='year-month (YYYYMM)')
        cv('hist_edges',     HIST_EDGES, ('hist_edge',), 'f4',
           long_name='log10 histogram bin edges for cost per datum')
        cv('lat_band_center',
           (LAT_EDGES[:-1] + LAT_EDGES[1:]) / 2, ('lat_band',), 'f4', units='degrees_north')
        depth_range_upper = np.array(DEPTH_RANGE_BOUNDS, dtype=np.int32)
        nc.createVariable('depth_range_upper', 'i4', ('depth_range',))[:] = depth_range_upper
        labels_var = nc.createVariable('depth_range_label', str, ('depth_range',))
        for i, lbl in enumerate(DEPTH_RANGE_LABELS):
            labels_var[i] = lbl

        # analysis 02
        cv('a02_T_mean_depth', res['a02']['T']['mean'], ('depth',), 'f4',
           long_name='Global mean T vs depth (all weighted observations; the same for every cost type)')
        cv('a02_S_mean_depth', res['a02']['S']['mean'], ('depth',), 'f4',
           long_name='Global mean S vs depth (all weighted observations; the same for every cost type)')
        nc.createVariable('a02_T_count_depth', 'i8', ('depth',))[:] = res['a02']['T']['count']
        # observations per (month, level), for the time-depth count grid
        for V in VARS:
            t = res.get('tdc', {}).get(V)
            if t is None or not len(t['yyyymm']):
                continue
            dim = f'tdc_month_{V}'
            nc.createDimension(dim, len(t['yyyymm']))
            nc.createVariable(f'tdc_{V}_yyyymm', 'i4', (dim,))[:] = t['yyyymm']
            x = nc.createVariable(f'tdc_{V}_count', 'i4', (dim, 'depth'), zlib=True)
            x[:] = t['count']
            x.long_name = f'number of {V} observations with weight > 0 per month and depth level (the same for every cost type)'
        nc.createVariable('a02_S_count_depth', 'i8', ('depth',))[:] = res['a02']['S']['count']

        mb = nc.createVariable('map_band_label', str, ('map_band',))
        for i, lbl in enumerate(map_band_labels()):
            mb[i] = lbl
        nc.setncattr('core_split', CORE_SPLIT)

        # map viewer: cost per datum sums and data counts per non-empty (time block, bin, level), true
        # weights, sparse: cell index = (block * (N_BINS + 1) + bin) * n_depths + level
        if res.get('viewer'):
            nc.setncattr('viewer_year0', VIEWER_YEAR0)
            nc.setncattr('viewer_block_years', VIEWER_BLOCK_YEARS)
            nc.setncattr('viewer_n_blocks', VIEWER_N_BLOCKS)
            nc.setncattr('viewer_cell_index', '(block * (n_bins + 1) + bin) * n_depths + level; bin 1-based')
            for (V, part), v in res['viewer'].items():
                dim = f'viewer_cell__{V}__{part}'
                nc.createDimension(dim, len(v['keys'][0]) if v['keys'] else 0)
                if not v['keys']:
                    continue
                nc.createVariable(f'viewer__{V}__{part}__cell', 'i8', (dim,), zlib=True)[:] = v['keys'][0]
                x = nc.createVariable(f'viewer__{V}__{part}__sum', 'f4', (dim,), zlib=True)
                x[:] = v['sum'][0]
                x.long_name = (f'{V} sum of (dV/sigma)^2 (true weights) per (year block, bin, level), {part}; '
                               f'divided by ..._n gives cost per datum')
                nc.createVariable(f'viewer__{V}__{part}__n', 'i4', (dim,), zlib=True)[:] = v['n'][0]
                if v.get('mis'):
                    x = nc.createVariable(f'viewer__{V}__{part}__misfit_sum', 'f4', (dim,), zlib=True)
                    x[:] = v['mis'][0]
                    x.long_name = (f'{V} sum of the signed misfit prof_{V} - reference per (year block, bin, '
                                   f'level); divided by ..._n gives the mean bias (a diagnostic, not a cost term)')
                    x.units = 'degC' if V == 'T' else 'psu'
                if v.get('sig'):
                    x = nc.createVariable(f'viewer__{V}__{part}__sigma_sum', 'f4', (dim,), zlib=True)
                    x[:] = v['sig'][0]
                    x.long_name = (f'{V} sum of the assumed error sigma (1/sqrt(true weight)) per (year block, bin, level); '
                                   f'divided by ..._n gives the mean sigma')
                    x.units = 'degC' if V == 'T' else 'psu'
                if v.get('nmis'):
                    x = nc.createVariable(f'viewer__{V}__{part}__nmisfit_sum', 'f4', (dim,), zlib=True)
                    x[:] = v['nmis'][0]
                    x.long_name = (f'{V} sum of the normalized misfit (prof_{V} - reference)/sigma (true weights) per (year '
                                   f'block, bin, level); divided by ..._n gives its mean (not squared, not a cost term)')

        # the split's mean term, this class's own bin means (per bin and level, and its mean over bins)
        for (V, wv), mt in res.get('meanterm', {}).items():
            cv(f'meanterm__{V}__{wv}__by_bin_depth', mt['cost'][1:], ('bin_a', 'depth'), 'f4',
               long_name=f'[a03] {V} split mean term w_mean*(mean(Vref)-mean(V))^2 per (bin, level), '
                         f'own bin means ({wv})')
            cv(f'meanterm__{V}__{wv}__mean_depth', mt['per_depth'], ('depth',), 'f4',
               long_name=f'[a03] {V} split mean term, mean over bins at each level ({wv})')
            nc.createVariable(f'meanterm__{V}__{wv}__nbins_depth', 'i8', ('depth',))[:] = mt['nbins']

        # biases
        for V in VARS:
            cv(f'bias_own_{V}', res['bias'][V][1:], ('bin_a', 'depth'), 'f4',
               long_name=f'Time-mean (prof_{V} - ref) per (bin, depth), this obs class only (split_own)')
            nc.createVariable(f'bias_own_count_{V}', 'i8', ('bin_a', 'depth'))[:] = \
                res[f'bias_count_{V}'][1:]
            pl = res.get('pooled', {}).get(V)
            if pl is not None:
                cv(f'bias_pooled_{V}', pl['bias'][1:], ('bin_a', 'depth'), 'f4',
                   long_name=f'mean(prof_{V}) - mean(ref) per (bin, depth), all obs classes pooled (split)')
                nc.createVariable(f'bias_pooled_count_{V}', 'i8', ('bin_a', 'depth'))[:] = pl['count'][1:]
                nc.setncattr(f'ecco_mean_term_{V}', pl['mean_cost'])
                nc.setncattr(f'ecco_mean_term_count_{V}', pl['mean_count'])

        # analyses 03–13
        for V in VARS:
            for sp in SPLIT_MODES:
                for wv in WEIGHT_VERS:
                    k = (V, sp, wv)
                    pfx = f'a__{V}__{sp}__{wv}'

                    # a03
                    r2 = res[('a03', *k)]
                    cv(f'a03__{pfx}__mean_depth', r2['mean'], ('depth',), 'f4',
                       long_name=f'[a03] {V} mean cost vs depth ({sp}, {wv})')
                    nc.createVariable(f'a03__{pfx}__count_depth', 'i8', ('depth',))[:] = r2['count']

                    # a07
                    r3 = res[('a07', *k)]
                    ym_idx = np.searchsorted(months, r3['yyyymm'])
                    tmp3 = np.full(len(months), np.nan, dtype=np.float32)
                    tmp3[ym_idx] = r3['mean_per_datum']
                    cv(f'a07__{pfx}__mean_per_datum_time', tmp3, ('month',), 'f4',
                       long_name=f'[a07] {V} mean cost per datum vs time ({sp}, {wv})')
                    cnt3 = np.zeros(len(months), dtype=np.int64)
                    cnt3[ym_idx] = r3['count']
                    nc.createVariable(f'a07__{pfx}__count_time', 'i8', ('month',))[:] = cnt3

                    # a08
                    r4 = res[('a08', *k)]
                    tmp4 = np.full(len(months), np.nan, dtype=np.float32)
                    tmp4[ym_idx] = r4['total']
                    cv(f'a08__{pfx}__total_cost_time', tmp4, ('month',), 'f4',
                       long_name=f'[a08] {V} total cost vs time ({sp}, {wv})')

                    # a09
                    r5 = res[('a09', *k)]
                    cv(f'a09__{pfx}__integrated_by_bin', r5['total'], ('bin_a',), 'f4',
                       long_name=f'[a09] {V} vertically integrated cost per geodesic bin ({sp}, {wv})')
                    cv(f'a10__{pfx}__per_datum_by_bin', r5['per_datum'], ('bin_a',), 'f4',
                       long_name=f'[a10] {V} integrated cost per datum per geodesic bin ({sp}, {wv})')
                    nc.createVariable(f'a09__{pfx}__count_bin', 'i8', ('bin_a',))[:] = r5['count']
                    rt = res[('a09tw', *k)]
                    cv(f'a09tw__{pfx}__thickness_weighted_by_bin', rt['total'], ('bin_a',), 'f4',
                       long_name=f'[a09] {V} cost per geodesic bin, thickness weighted: sum over profiles of '
                                 f'sum_k c_k dz_k / sum_k dz_k (non-empty levels) ({sp}, {wv})')
                    nc.createVariable(f'a09tw__{pfx}__profiles_bin', 'i8', ('bin_a',))[:] = rt['count']
                    if ('a09b', *k) in res:
                        rb = res[('a09b', *k)]
                        cv(f'a09b__{pfx}__total_band_bin', rb['total'], ('map_band', 'bin_a'), 'f4',
                           long_name=f'[a09] {V} cost per geodesic bin and depth band ({sp}, {wv})')
                        nc.createVariable(f'a09b__{pfx}__count_band_bin', 'i8', ('map_band', 'bin_a'),
                                          zlib=True)[:] = rb['count']
                        nc.createVariable(f'a09b__{pfx}__nprof_band_bin', 'i8', ('map_band', 'bin_a'),
                                          zlib=True)[:] = rb['nprof']

                    # a11
                    r7 = res[('a11', *k)]
                    cv(f'a11__{pfx}__zonal_mean_depth', r7['mean'], ('lat_band', 'depth'), 'f4',
                       long_name=f'[a11] {V} zonal mean cost per datum vs depth ({sp}, {wv})')

                    # a12
                    nc.createVariable(f'a12__{pfx}__histogram', 'f4', ('hist_bin',)
                                      )[:] = res[('a12', *k)]

                    # a06
                    cv(f'a06__{pfx}__by_depth_range', res[('a06', *k)], ('depth_range',), 'f4',
                       long_name=f'[a06] {V} mean cost per datum by depth range ({sp}, {wv})')

                    # a13
                    for pe in PERIODS:
                        r11 = res[('a13', *k, pe)]
                        cv(f'a13__{pfx}__{pe}__mean_depth', r11['mean'], ('depth',), 'f4',
                           long_name=f'[a13] {V} mean cost per datum vs depth, {pe} ({sp}, {wv})')
                        nc.createVariable(f'a13__{pfx}__{pe}__count_depth', 'i8', ('depth',))[:] = r11['count']

    print(f'  wrote {path}')

# ---------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------

_V_COLOR = {'T': 'tab:red', 'S': 'tab:blue'}
_SP_LS   = {'unsplit': '--', 'split': '-', 'split_own': ':'}
# What the figures call the cost parts (ECCO's cost is the anomaly term plus the mean term, V4r6's published settings;
# the unsplit is our comparison and isn't part of ECCO's fit). Legends list ECCO's terms first.
NAME_MEAN, NAME_ANOM, NAME_TOTAL = 'ECCO mean term', 'ECCO anomaly term', 'total misfit (not in ECCO)'
NAME_OFFSET_N = 'offset, counted once per datum (not in ECCO)'
_WV_COLOR = {'final': 'tab:blue', 'nosf': 'tab:orange', 'true': 'tab:red'}
# Time-series split/unsplit: slightly darker shade + circle markers for split
_TS_SP_COLOR = {
    ('T', 'unsplit'): 'tab:red',  ('T', 'split'): '#8B0000', ('T', 'split_own'): '#E8865A',
    ('S', 'unsplit'): 'tab:blue', ('S', 'split'): '#00008B', ('S', 'split_own'): '#5AA8E8',
}
_SP_MARKER = {'unsplit': '', 'split': ''}
# Only suppress depth levels with zero observations. The Mediterranean spike in XBT below
# ~2200 m (T ≈ 13 °C) is real data and is explained in the report's Analysis 02 note.
_MIN_DEPTH_COUNT = 1
# Analysis 04: a level's mean over bin sets is drawn only with at least this many bin sets
_MIN_BIN_SETS = 30


# Fixed margins (fractions of the figure): every cost type of a figure is then saved at the same size
# with its axes at the same pixel positions, so switching tabs changes only the plotted data.
# (bbox_inches='tight' would crop each image to its own titles and legends, which shifts the frame.)
_MARGINS = dict(left=0.09, right=0.97, bottom=0.11, top=0.88)


def _savefig(fig, path, margins=True, dpi=110):
    """Save at a fixed size (see _MARGINS) as a 256-color PNG: these plots have few colors, so this
    looks the same and is about half the size of a full-color PNG."""
    import io
    from PIL import Image
    path.parent.mkdir(parents=True, exist_ok=True)
    if margins:
        fig.subplots_adjust(**(margins if isinstance(margins, dict) else _MARGINS))
    buf = io.BytesIO()
    fig.savefig(buf, dpi=dpi, format='png')
    plt.close(fig)
    img = Image.open(buf).convert('RGB').quantize(colors=256, method=Image.Quantize.MEDIANCUT,
                                                  dither=Image.Dither.NONE)
    img.save(path, optimize=True)


def _decimal_year(ym):
    ym = np.asarray(ym, dtype=int)
    return (ym // 100) + (ym % 100 - 0.5) / 12.0


def _span(arrays, positive=False):
    vals = [np.asarray(a, dtype=float).ravel() for a in arrays]
    v = np.concatenate(vals) if vals else np.array([])
    v = v[np.isfinite(v) & ((v > 0) if positive else True)]
    return (float(v.min()), float(v.max())) if v.size else None


def _pad(span, frac=0.05, zero=False):
    if span is None:
        return None
    lo, hi = span
    if zero:
        lo = min(lo, 0.0)
    d = (hi - lo) * frac or abs(hi) * frac or 1.0
    return (0.0 if zero and lo == 0 else lo - d, hi + d)


def _p98(arrays):
    vals = [p for a in arrays
            for p in [np.nanpercentile(a[np.isfinite(a)], 98) if np.isfinite(a).any() else np.nan]]
    vmax = np.nanmax(vals) if np.isfinite(vals).any() else np.nan
    return float(vmax) if np.isfinite(vmax) and vmax > 0 else 1.0


def _binned(res, V, wv, field, key='a09'):
    """Per-bin map values (analyses 09/10), NaN in bins with no data."""
    r = res[(key, V, 'unsplit', wv)]
    return np.where(r['count'] > 0, r[field], np.nan)


def _shared_limits(results):
    """Axis limits per (analysis, variable) spanning every cost type's results."""
    rs = list(results.values())
    lims = {}
    for V in VARS:
        lims[('a02', V)] = _pad(_span(
            [np.where(r['a02'][V]['count'] >= _MIN_DEPTH_COUNT, r['a02'][V]['mean'], np.nan) for r in rs]))
        for an, wvs in (('03', WEIGHT_VERS), ('05', ('true',))):
            lims[(f'a{an}', V)] = _pad(_span(
                [np.where(r[('a03', V, sp, wv)]['count'] >= _MIN_DEPTH_COUNT, r[('a03', V, sp, wv)]['mean'], np.nan)
                 for r in rs for sp in SPLIT_MODES for wv in wvs]
                + ([np.where(r[('a03', V, 'split_own', wv)]['count'] >= _MIN_DEPTH_COUNT,
                             mean_term_per_datum(r['meanterm'][(V, wv)], r[('a03', V, 'split_own', wv)]['count'])
                             + r[('a03', V, 'split_own', wv)]['mean'], np.nan)
                    for r in rs for wv in wvs if (V, wv) in r.get('meanterm', {})] if an == '03' else [])), zero=True)
        lims[('a07', V)] = _pad(_span([r[('a07', V, sp, 'true')]['mean_per_datum']
                                       for r in rs for sp in SPLIT_MODES]), zero=True)
        s4 = _span([r[('a08', V, 'unsplit', wv)]['total'] for r in rs for wv in WEIGHT_VERS], positive=True)
        lims[('a08', V)] = None if s4 is None else (s4[0] / 1.5, s4[1] * 1.5)
        lims[('a09', V)] = _p98([_binned(r, V, 'final', 'total') for r in rs])
        lims[('a09tw', V)] = _p98([_binned(r, V, 'final', 'total', 'a09tw') for r in rs])
        lims[('a10', V)] = _p98([_binned(r, V, 'true', 'per_datum') for r in rs])
        for j in range(len(MAP_DEPTH_BANDS)):
            def band_vals(r, wv, field):
                rb = r.get(('a09b', V, 'unsplit', wv))
                return np.full(N_BINS, np.nan) if rb is None else np.where(rb['count'][j] > 0, rb[field][j], np.nan)
            lims[('a09', V, j)] = _p98([band_vals(r, 'final', 'total') for r in rs])
            lims[('a10', V, j)] = _p98([band_vals(r, 'true', 'per_datum') for r in rs])
        # analysis 11: one color scale for the three parts (all per datum of the band and level now)
        lims[('a11', V)] = _p98([z for r in rs for part in ('unsplit', 'anomaly', 'mean')
                                 for z in [_zonal(r, V, part, 'split_own')] if z is not None] or [np.full(1, np.nan)])
        lims[('a10mean', V)] = _p98([v for r in rs for v in [_bin_part(r, V, 'mean', 'split_own')] if v is not None]
                                    or [np.full(N_BINS, np.nan)])
        for j in range(len(MAP_DEPTH_BANDS)):
            lims[('a10mean', V, j)] = _p98([v for r in rs for v in [_bin_part(r, V, 'mean', 'split_own', j)]
                                            if v is not None] or [np.full(N_BINS, np.nan)])
        lims[('a12', V)] = _pad(_span([h / h.sum() for r in rs for wv in WEIGHT_VERS
                                       for h in [r[('a12', V, 'unsplit', wv)]] if h.sum() > 0]), zero=True)
        lims[('a13', V)] = _pad(_span([np.where(r[('a13', V, sp, 'true', pe)]['count'] > 0,
                                                r[('a13', V, sp, 'true', pe)]['mean'], np.nan)
                                       for r in rs for sp in SPLIT_MODES for pe in PERIODS]), zero=True)
        lims[('a06', V)] = _pad(_span([r[('a06', V, sp, 'true')] for r in rs for sp in SPLIT_MODES]),
                                frac=0.1, zero=True)
    for an, key in (('a02', None), ('a03', ('a03', 'unsplit', 'final'))):
        lims[(an, 'n')] = _log_lim([r['a02'][V]['count'] if key is None else r[(key[0], V, *key[1:])]['count']
                                    for r in rs for V in VARS])
    lims[('a13', 'n')] = _log_lim([r[('a13', V, 'unsplit', 'true', pe)]['count'] for r in rs for V in VARS
                                   for pe in PERIODS])
    nps = [r[('a09tw', V, 'unsplit', 'true')]['count'] for r in rs for V in VARS if ('a09tw', V, 'unsplit', 'true') in r]
    s_np = _span(nps, positive=True)
    lims[('a10', 'nprof')] = None if s_np is None else (1, max(s_np[1], 10))
    lims[('a08', 'n')] = _log_lim([r[('a07', V, 'unsplit', 'true')]['count'] for r in rs for V in VARS])
    lims['year'] = _pad(_span([_decimal_year(r[('a07', V, sp, 'true')]['yyyymm'])
                               for r in rs for V in VARS for sp in SPLIT_MODES]), frac=0.01)
    return lims


_CT_LABEL = {'vs_clim': 'vs climatology (WOA23)', 'vs_model': 'vs model (v4r6 monthly means)'}


def ct_label(ct):
    """A cost type's label for figure titles: vs_<name> -> 'vs <name> (monthly means)'."""
    return _CT_LABEL.get(ct) or (f'vs {ct[3:]} (monthly means)' if ct.startswith('vs_') else ct)


def _log_lim(arrays):
    s = _span(arrays, positive=True)
    return None if s is None else (max(s[0] / 1.5, 0.8), s[1] * 1.5)


def _depth_figure(n_main, width_main=4.5, height=6):
    """Figure with ``n_main`` depth panels and a narrow panel on the right for the number of data."""
    fig = plt.figure(figsize=(width_main * n_main + 1.8, height))
    gs = fig.add_gridspec(1, n_main + 1, width_ratios=[4] * n_main + [1.2], wspace=0.12)
    axes = [fig.add_subplot(gs[0, 0])]
    axes += [fig.add_subplot(gs[0, i], sharey=axes[0]) for i in range(1, n_main + 1)]
    for ax in axes[1:]:
        ax.tick_params(labelleft=False)     # shared depth axis: labels on the first panel only
    return fig, axes[:-1], axes[-1]


def _count_ticks(axis, lim, max_labels=5):
    """Readable log ticks for a count axis: at most ``max_labels`` labels (1, 1-3, 1-2-5 or every few
    powers of ten, depending on the range), short labels (2k, 50k, 1M), and a faint minor grid."""
    from matplotlib.ticker import FixedLocator, FuncFormatter, LogLocator, NullFormatter

    def fmt(v, _):
        for div, suf in ((1e9, 'G'), (1e6, 'M'), (1e3, 'k')):
            if v >= div:
                return f'{v / div:g}{suf}'
        return f'{v:g}'
    lo, hi = lim if lim else axis.get_view_interval()
    lo, hi = max(lo, 1e-9), max(hi, lo * 10)
    e0, e1 = int(np.floor(np.log10(lo))), int(np.ceil(np.log10(hi)))
    for subs in ((1, 2, 5), (1, 3), (1,)):
        ticks = [m * 10.0 ** e for e in range(e0, e1 + 1) for m in subs if lo <= m * 10.0 ** e <= hi]
        if len(ticks) <= max_labels:
            break
    else:
        step = int(np.ceil(len(ticks) / max_labels))
        ticks = ticks[::step]
    axis.set_major_locator(FixedLocator(ticks))
    axis.set_major_formatter(FuncFormatter(fmt))
    axis.set_minor_locator(LogLocator(base=10, subs=np.arange(2, 10), numticks=30))
    axis.set_minor_formatter(NullFormatter())


def _count_panel(ax, counts, depth, lim):
    """Number of data per depth level (log scale), one line per variable."""
    for V, c in counts.items():
        ax.semilogx(np.where(c > 0, c, np.nan), depth, color=_V_COLOR[V], label=V, lw=1.1)
    _apply(ax.set_xlim, lim)
    _count_ticks(ax.xaxis, lim, 4)
    ax.tick_params(axis='x', labelsize=7, labelrotation=90)
    ax.grid(True, which='minor', axis='x', alpha=0.2, lw=0.4)
    ax.set_xlabel('# data')
    ax.set_title('n')
    ax.tick_params(labelleft=False)
    if len(counts) > 1:
        ax.legend(fontsize=7)


def _no_data_text(V):
    return f'no {V} data in this obs class'


def _panels(axes, active_vars):
    """(ax, V) for each variable with data; a panel for a variable without data (e.g. S for XBT) is
    kept empty with a note, so every obs class has the same figure layout."""
    for ax, V in zip(axes, VARS):
        if V in active_vars:
            yield ax, V
        else:
            ax.text(0.5, 0.5, _no_data_text(V), transform=ax.transAxes, ha='center', va='center',
                    fontsize=11, color='#888')
            ax.set_title(V)
            # keep the frame and any shared axis (depth, year); hide this panel's own value axis
            shared_x = len(ax.get_shared_x_axes().get_siblings(ax)) > 1
            shared_y = len(ax.get_shared_y_axes().get_siblings(ax)) > 1
            if not shared_x:
                ax.set_xticks([])
            if not shared_y:
                ax.set_yticks([])
            else:
                ax.tick_params(labelleft=False)
            ax.grid(False)


def _no_data_figure(path, figsize, V, title):
    """Placeholder image for a per-variable figure of a variable the obs class doesn't have, the same
    size as the real figure, so the report stacks the same figures for every obs class."""
    fig = plt.figure(figsize=figsize)
    fig.text(0.5, 0.5, _no_data_text(V), ha='center', va='center', fontsize=14, color='#888')
    fig.suptitle(title, fontsize=11, y=0.97)
    _savefig(fig, path, margins=False)


def _apply(set_lim, lim):
    if lim is not None:
        set_lim(*lim)


def _make_figures(res, source, fig_dir, lims=None, cost_type=None):
    """Generate all 10 analysis figures; ``lims`` (from _shared_limits) fixes the axis ranges."""
    lims = lims if lims is not None else _shared_limits({'_': res})
    ctl = f' — {ct_label(cost_type)}' if cost_type else ''
    depth = res['depth']
    _dmax = float(np.nanmax(depth)) * 1.05  # bottom of every depth axis

    # Only plot variables that have valid data in this obs class (e.g. XBT has no S)
    active_vars = [V for V in VARS if np.isfinite(res['a02'][V]['mean']).any()]
    if not active_vars:
        return
    nv = len(VARS)   # one panel per variable in every obs class; missing ones stay empty (_panels)

    # ---- Analysis 02: T and S mean profile ----
    fig, axes, cax = _depth_figure(nv, 4)
    for ax, V in _panels(axes, active_vars):
        m = res['a02'][V]['mean']
        c = res['a02'][V]['count']
        m_plot = np.where(c >= _MIN_DEPTH_COUNT, m, np.nan)
        ax.plot(m_plot, depth, color=_V_COLOR[V])
        ax.set_xlabel(f'Mean {V} (°C)' if V == 'T' else f'Mean {V} (psu)')
        ax.set_ylabel('Depth (m)') if ax is axes[0] else None
        ax.set_title(f'{V} (n_max={c.max():,.0f})')
        _apply(ax.set_xlim, lims[('a02', V)])
    _count_panel(cax, {V: res['a02'][V]['count'] for V in active_vars}, depth, lims[('a02', 'n')])
    axes[0].set_ylim(_dmax, 0)
    fig.suptitle(f'{source}: Analysis 02 — Global mean T & S vs depth (observations only)')
    _savefig(fig, fig_dir / '02_mean_T_S_depth.png')

    # ---- Analysis 03: cost vs depth, unsplit and the two terms of the split (core split) ----
    # Each line is a mean over the geodesic bins' data at each level: unsplit cost, the split's anomaly
    # term (mean over data), and its mean term (mean over bins, one term per bin). CORE_SPLIT picks which
    # bin means the split uses; the other split is shown in analysis 14.
    core = 'split_own' if CORE_SPLIT == 'own' else 'split'
    _part_ls = {'unsplit': '--', 'anomaly': '-', 'mean': ':'}
    def _depth_lines(ax, V, wvs, with_mean):
        c = res[('a03', V, 'unsplit', 'final')]['count']  # all data at the level (the total misfit's)
        cs = res[('a03', V, core, 'final')]['count']        # the split data: in a bin set (bin and offset)
        for wv in wvs:
            # every ECCO line per split datum of the level, so anomaly + mean = ECCO's cost exactly; the total
            # misfit per datum of all the level's data (they differ by the few data without a bin or offset)
            an_ = np.where(cs >= _MIN_DEPTH_COUNT, res[('a03', V, core, wv)]['mean'], np.nan)
            if with_mean and CORE_SPLIT == 'own' and (V, wv) in res.get('meanterm', {}):
                mt = np.where(cs >= _MIN_DEPTH_COUNT, mean_term_per_datum(res['meanterm'][(V, wv)], cs), np.nan)
                ax.plot(an_ + mt, depth, ls='-', color=_WV_COLOR[wv], label=f'{wv} ECCO cost (mean + anomaly)', lw=2.0)
                ax.plot(mt, depth, ls=_part_ls['mean'], color=_WV_COLOR[wv], label=f'{wv} {NAME_MEAN}', lw=1.4)
            ax.plot(an_, depth, ls=(0, (6, 2)) if with_mean else '-', color=_WV_COLOR[wv], label=f'{wv} {NAME_ANOM}', lw=1.1)
            if not with_mean and wv == 'true' and CORE_SPLIT == 'own' and (V, wv) in res.get('meanterm', {}):
                on = offset_n_per_datum(res['meanterm'][(V, wv)], res[f'bias_count_{V}'], cs)
                ax.plot(np.where(cs >= _MIN_DEPTH_COUNT, on, np.nan), depth, ls=':', color=_WV_COLOR[wv],
                        label=f'{wv} {NAME_OFFSET_N}', lw=1.4)
            tot = np.where(c >= _MIN_DEPTH_COUNT, res[('a03', V, 'unsplit', wv)]['mean'], np.nan)
            ax.plot(tot, depth, ls='--', color=_WV_COLOR[wv], alpha=0.6, label=f'{wv} {NAME_TOTAL}', lw=1.0)

    how = 'own bin means' if CORE_SPLIT == 'own' else 'bin means pooled over all obs classes'
    for an, wvs, title_sfx, xlab in [
        ('03', WEIGHT_VERS, 'cost per datum, three weight versions',
         'cost per datum, (misfit/σ)²'),
        ('05', ('true',),   'cost per datum in σ units, true weights', '(ref − obs)²/σ² per datum'),
    ]:
        zoom = an == '03'          # 03: a second row, the same lines with the cost axis limited to 0-2
        fig = plt.figure(figsize=(5 * nv + 1.8, 11 if zoom else 6))
        gs = fig.add_gridspec(2 if zoom else 1, nv + 1, width_ratios=[4] * nv + [1.2], wspace=0.12,
                              hspace=0.28)
        rows = []
        for r in range(2 if zoom else 1):
            ax0 = fig.add_subplot(gs[r, 0]) if r == 0 else fig.add_subplot(gs[r, 0], sharey=rows[0][0][0])
            axs = [ax0] + [fig.add_subplot(gs[r, i], sharey=ax0) for i in range(1, nv + 1)]
            for a_ in axs[1:]:
                a_.tick_params(labelleft=False)
            rows.append((axs[:-1], axs[-1]))
        for r, (axes, cax) in enumerate(rows):
            for ax, V in _panels(axes, active_vars):
                _depth_lines(ax, V, wvs, an == '03')
                ax.set_xlabel(f'{V} {xlab or title_sfx}' + (' (zoom: 0–2)' if r == 1 else ''))
                ax.set_ylabel('Depth (m)') if ax is axes[0] else None
                ax.set_title(V if r == 0 else f'{V}, cost axis 0–2')
                if r == 0:
                    ax.legend(fontsize=7, title='weight version, part' if an == '03' else None, title_fontsize=7)
                    _apply(ax.set_xlim, lims[(f'a{an}', V)])
                else:
                    ax.set_xlim(0, 2)
            _count_panel(cax, {V: res[('a03', V, 'unsplit', 'final')]['count'] for V in active_vars},
                         depth, lims[('a03', 'n')])
        rows[0][0][0].set_ylim(_dmax, 0)
        if an == '03':
            ttl = f"{source}: Analysis 03 — {title_sfx} vs depth: ECCO's terms and the total misfit ({how}){ctl}"
        else:
            ttl = (f'{source}: Analysis 05 — {title_sfx} vs depth ({how}){ctl}\n'
                   'ECCO anomaly term, the offset counted once per datum, and the total misfit')
        fig.suptitle(ttl, fontsize=11)
        _savefig(fig, fig_dir / f'{an}_cost_depth_{source}.png',
                 margins=dict(left=0.09, right=0.97, bottom=0.06, top=0.93) if zoom else True)

    # ---- Analysis 14: the split computed both ways ----
    fig, axes, cax = _depth_figure(nv, 5)
    for ax, V in _panels(axes, active_vars):
        c = res[('a03', V, 'unsplit', 'true')]['count']
        for sp, lab, col in (('split_own', f'{NAME_ANOM}, own bin means', 'tab:blue'),
                             ('split', f'{NAME_ANOM}, pooled bin means (cost_profiles.F)', 'tab:red'), ('unsplit', NAME_TOTAL, 'k')):
            m = np.where(c >= _MIN_DEPTH_COUNT, res[('a03', V, sp, 'true')]['mean'], np.nan)
            ax.plot(m, depth, color=col, ls='--' if sp == 'unsplit' else '-', lw=1.2, label=lab)
        ax.set_xlabel(f'{V} mean cost per datum (true)')
        ax.set_ylabel('Depth (m)') if ax is axes[0] else None
        ax.set_title(V)
        ax.legend(fontsize=7)
        _apply(ax.set_xlim, lims[('a05', V)])
    _count_panel(cax, {V: res[('a03', V, 'unsplit', 'true')]['count'] for V in active_vars}, depth,
                 lims[('a03', 'n')])
    axes[0].set_ylim(_dmax, 0)
    fig.suptitle(f'{source}: Analysis 14 — ECCO anomaly term with own vs pooled bin means{ctl}', fontsize=11)
    _savefig(fig, fig_dir / f'14_split_bin_means_{source}.png')

    # ---- Analysis 07: mean cost per datum vs time ----
    fig, axes = plt.subplots(nv, 1, figsize=(10, 3.5*nv + 1), sharex=True, squeeze=False)
    axes = axes.flatten()
    for ax, V in _panels(axes, active_vars):
        any_data = False
        for sp, lab in ((core, NAME_ANOM), ('unsplit', NAME_TOTAL)):
            r = res[('a07', V, sp, 'true')]
            if len(r['yyyymm']) == 0:
                continue
            any_data = True
            x = _decimal_year(r['yyyymm'])
            ax.plot(x, r['mean_per_datum'],
                    color=_TS_SP_COLOR[(V, 'unsplit' if sp == 'unsplit' else 'split')],
                    ls='--' if sp == 'unsplit' else '-', label=lab, lw=1.1)
        ax.set_ylabel(f'{V} mean cost/datum')
        if any_data:
            ax.legend(fontsize=7)
        _apply(ax.set_ylim, lims[('a07', V)])
        _apply(ax.set_xlim, lims['year'])
    axes[-1].set_xlabel('Year')
    fig.suptitle(f'{source}: Analysis 07 — Mean cost per datum vs time (true weights){ctl}')
    _savefig(fig, fig_dir / f'07_cost_per_datum_time_{source}.png')

    # ---- Analysis 08: total cost vs time ----
    fig = plt.figure(figsize=(10, 3.5 * nv + 2.2))
    gs = fig.add_gridspec(nv + 1, 1, height_ratios=[1.1] + [3] * nv, hspace=0.12)
    nax = fig.add_subplot(gs[0])
    axes = [fig.add_subplot(gs[i + 1], sharex=nax) for i in range(nv)]
    for V in active_vars:
        r = res[('a07', V, 'unsplit', 'true')]
        if len(r['yyyymm']):
            nax.semilogy(_decimal_year(r['yyyymm']), np.where(r['count'] > 0, r['count'], np.nan),
                         color=_V_COLOR[V], label=V, lw=1.0)
    nax.set_ylabel('# data\nper month')
    _count_ticks(nax.yaxis, lims[('a08', 'n')], 4)
    nax.tick_params(axis='y', labelsize=7)
    nax.grid(True, which='minor', axis='y', alpha=0.2, lw=0.4)
    _apply(nax.set_ylim, lims[('a08', 'n')])
    nax.tick_params(labelbottom=False)
    if len(active_vars) > 1:
        nax.legend(fontsize=7)
    for ax, V in _panels(axes, active_vars):
        if ax is not axes[-1]:
            ax.tick_params(labelbottom=False)
        for wv in WEIGHT_VERS:
            r = res[('a08', V, 'unsplit', wv)]
            if len(r['yyyymm']) == 0:
                continue
            x = _decimal_year(r['yyyymm'])
            ax.semilogy(x, np.where(np.array(r['total']) > 0, r['total'], np.nan),
                        color=_WV_COLOR[wv], label=wv, lw=1.1)
        ax.set_ylabel(f'{V} total cost\n(sum over the month)')
        ax.legend(fontsize=7)
        _apply(ax.set_ylim, lims[('a08', V)])
        _apply(ax.set_xlim, lims['year'])
    axes[-1].set_xlabel('Year')
    fig.suptitle(f'{source}: Analysis 08 — Total cost per month (sum over all data), total misfit (not in ECCO){ctl}')
    _savefig(fig, fig_dir / f'08_total_cost_time_{source}.png')

    # ---- Analyses 09/10: spatial map ----
    try:
        _make_spatial_map(res, source, fig_dir, active_vars, lims, ctl)
    except Exception as exc:
        print(f'  [warn] spatial map failed: {exc}')

    # ---- Analysis 11: zonal mean cost per datum vs depth: unsplit, anomaly and mean term ----
    lat_centers = (LAT_EDGES[:-1] + LAT_EDGES[1:]) / 2
    for V in VARS:
        for part, psfx in _PARTS:
            path = fig_dir / f'11_zonal_{V}_{source}{psfx}.png'
            tt = f'{source}: Analysis 11 — Zonal mean {V} {_PART_TITLE[part]} (true){ctl}'
            if V not in active_vars:
                _no_data_figure(path, (11, 6), V, tt)
                continue
            r = _zonal(res, V, part, core)
            if r is None or not np.isfinite(r).any():
                _no_data_figure(path, (11, 6), V, tt + ' — not available')
                continue
            fig = plt.figure(figsize=(11, 6))
            gs = fig.add_gridspec(1, 2, width_ratios=[5, 1], wspace=0.08)
            ax = fig.add_subplot(gs[0])
            cax = fig.add_subplot(gs[1], sharey=ax)
            _count_panel(cax, {V: res[('a03', V, 'unsplit', 'true')]['count']}, depth, lims[('a03', 'n')])
            vmax = lims[('a11', V)]
            im = ax.contourf(lat_centers, depth, r.T, levels=np.linspace(0, vmax, 21),
                             cmap='YlOrRd', extend='max')
            ax.set_ylim(_dmax, 0)
            ax.set_xlim(LAT_EDGES[0], LAT_EDGES[-1])
            plt.colorbar(im, ax=ax, label=f'{V} {_PART_TITLE[part]} (ΔV/σ)²', pad=0.02)
            ax.set_xlabel('Latitude (°N)')
            ax.set_ylabel('Depth (m)')
            fig.suptitle(tt)
            _savefig(fig, path)

    # ---- Analysis 12: histogram ----
    fig, axes = plt.subplots(1, nv, figsize=(5*nv + 1, 5), squeeze=False)
    axes = axes.flatten()
    bin_centers = (HIST_EDGES[:-1] + HIST_EDGES[1:]) / 2
    for ax, V in _panels(axes, active_vars):
        ntot = int(np.sum(res[('a03', V, 'unsplit', 'true')]['count']))   # all data with a cost (any level)
        for wv in WEIGHT_VERS:
            h = res[('a12', V, 'unsplit', wv)]
            if h.sum() > 0:
                out = ntot - int(h.sum())     # cost 0, or outside 10^-4 .. 10^5 (not in the histogram)
                ax.plot(bin_centers, h / h.sum(), color=_WV_COLOR[wv], lw=1.2,
                        label=f'{wv} ({out:,} of {ntot:,} data outside 10⁻⁴–10⁵ or 0, not shown)')
        ax.axvline(np.log10(100), color='k', ls=':', lw=1, label='QC limit=100')
        ax.set_xlabel(f'log₁₀({V} cost per datum)')
        ax.set_ylabel('Density')
        ax.set_title(V)
        ax.legend(fontsize=7)
        ax.set_xlim(HIST_EDGES[0], HIST_EDGES[-1])
        _apply(ax.set_ylim, lims[('a12', V)])
    fig.suptitle(f'{source}: Analysis 12 — Histogram of cost per datum{ctl}')
    _savefig(fig, fig_dir / f'12_histogram_{source}.png')

    # ---- Analysis 06: depth-range summary ----
    fig, axes = plt.subplots(1, nv, figsize=(5*nv + 1, 5), squeeze=False)
    axes = axes.flatten()
    x = np.arange(N_DEPTH_RANGES)
    bars = ((core, NAME_ANOM), ('unsplit', NAME_TOTAL))
    width = 0.8 / len(bars)
    for ax, V in _panels(axes, active_vars):
        for i, (sp, lab) in enumerate(bars):
            vals = res[('a06', V, sp, 'true')]
            ax.bar(x + i * width, vals, width, label=lab, alpha=0.8)
        ax.set_xticks(x + width * (len(bars) - 1) / 2)
        ax.set_xticklabels(DEPTH_RANGE_LABELS, rotation=30, ha='right', fontsize=8)
        ax.set_ylabel(f'{V} mean cost per datum (ΔV/σ)²')
        ax.set_title(V)
        ax.legend(fontsize=7)
        _apply(ax.set_ylim, lims[('a06', V)])
    fig.suptitle(f'{source}: Analysis 06 — Mean cost per datum by depth range{ctl}')
    _savefig(fig, fig_dir / f'06_depth_ranges_{source}.png')

    # ---- Analysis 13: cost per datum vs depth, inside vs after the climatology's years ----
    has_after = any(res[('a13', V, 'unsplit', 'true', 'after_clim_years')]['count'].sum() for V in active_vars)
    if has_after:
        last = max(int(np.max(res[('a07', V, 'unsplit', 'true')]['yyyymm'])) // 100
                   for V in active_vars if len(res[('a07', V, 'unsplit', 'true')]['yyyymm']))
        after = f'{CLIM_YEARS[1] + 1}' + (f'–{last}' if last > CLIM_YEARS[1] + 1 else '')
        pe_style = {'in_clim_years': ('tab:blue', f'{CLIM_YEARS[0]}–{CLIM_YEARS[1]} (in climatology)'),
                    'after_clim_years': ('tab:red', f'{after} (after climatology)')}
        fig, axes, cax = _depth_figure(nv, 5)
        for ax, V in _panels(axes, active_vars):
            for pe, (col, lab) in pe_style.items():
                for sp, sl in ((core, 'ECCO anomaly term'), ('unsplit', 'total misfit')):
                    r = res[('a13', V, sp, 'true', pe)]
                    m = np.where(r['count'] > 0, r['mean'], np.nan)
                    ax.plot(m, depth, color=col, ls='--' if sp == 'unsplit' else '-', lw=1.2,
                            label=f'{lab}, {sl}: {r["mean_0_2000"]:.2f}')
            ax.set_xlabel(f'{V} mean cost per datum (true)')
            ax.set_ylabel('Depth (m)') if ax is axes[0] else None
            ax.set_title(V)
            ax.legend(fontsize=7, title='period, cost part: 0–2000 m mean', title_fontsize=7)
            _apply(ax.set_xlim, lims[('a13', V)])
        for pe, (col, lab) in pe_style.items():
            c = res[('a13', active_vars[0], 'unsplit', 'true', pe)]['count']
            cax.semilogx(np.where(c > 0, c, np.nan), depth, color=col, lw=1.1, label=lab.split(' (')[0])
        _apply(cax.set_xlim, lims[('a13', 'n')])
        _count_ticks(cax.xaxis, lims[('a13', 'n')], 4)
        cax.tick_params(axis='x', labelsize=7, labelrotation=90)
        cax.grid(True, which='minor', axis='x', alpha=0.2, lw=0.4)
        cax.set_xlabel('# data')
        cax.set_title(f'n ({active_vars[0]})')
        cax.tick_params(labelleft=False)
        cax.legend(fontsize=7)
        axes[0].set_ylim(_dmax, 0)
        fig.suptitle(f'{source}: Analysis 13 — cost per datum vs depth, data inside vs after the '
                     f'climatology\'s years ({CLIM_YEARS[0]}–{CLIM_YEARS[1]})\n{ctl.lstrip(" —")}', fontsize=11)
        _savefig(fig, fig_dir / f'13_clim_years_{source}.png')

    # ---- Analysis 01: number of observations per month and depth band ----
    if res.get('tdc'):
        _count_grid_figure(res, source, fig_dir, active_vars, ctl)

    # ---- Analysis 04: the ECCO mean term per bin set, and the offsets themselves ----
    if CORE_SPLIT == 'own' and res.get('meanterm') and res.get('bias'):
        _mean_term_per_bin_figure(res, source, fig_dir, active_vars, ctl, _dmax)


def _mean_term_per_bin_figure(res, source, fig_dir, active_vars, ctl, dmax):
    """Analysis 04: per depth level k, over the bin sets B of the level (bins with data at k, own bin means):
    left, the typical bin set's ECCO mean term M_k = (1/|B_k|) sum_B J^m_B, per weight version (analysis 03's
    mean-term line is the same sum divided by the level's data instead, M_k / nbar_k); right, the offsets
    b_B = mean(ref - V) over the bin set's data (V observed, ref the reference; the misfit's sign everywhere on the
    site), in degC or psu: their mean
    (signed) and the mean of |b_B| over the bin sets; side panel, the number of bin sets |B_k| (linear axis)."""
    depth = res['depth']
    nv = len(VARS)
    # one row per variable: the mean term, the offsets, and the number of bin sets
    fig = plt.figure(figsize=(12.5, 5.6 * nv + 0.6))
    gs = fig.add_gridspec(nv, 3, width_ratios=[4, 4, 1.2], wspace=0.14, hspace=0.32)
    ax0 = fig.add_subplot(gs[0, 0])
    rows = []
    for i in range(nv):
        r = [ax0 if i == 0 else fig.add_subplot(gs[i, 0], sharey=ax0)] + [fig.add_subplot(gs[i, c], sharey=ax0) for c in (1, 2)]
        for a_ in r[1:]:
            a_.tick_params(labelleft=False)
        r[0].set_ylabel('Depth (m)')
        rows.append(r)
    nb = {}
    for i, V in enumerate(VARS):
        am, ab, cax = rows[i]
        if V not in active_vars or V not in res['bias']:
            for a_ in (am, ab):
                a_.text(0.5, 0.5, _no_data_text(V), transform=a_.transAxes, ha='center', va='center', color='#888')
            continue
        for wv in WEIGHT_VERS:
            mt = res['meanterm'].get((V, wv))
            if mt is None:
                continue
            n_ = np.asarray(mt['nbins'], float)
            am.plot(np.where(n_ >= _MIN_BIN_SETS, mt['per_depth'], np.nan), depth, color=_WV_COLOR[wv], lw=1.3,
                    label=f'{wv}: M_k, mean over bin sets')
            nb[V] = n_
        b = -res['bias'][V][1:]                                 # ref - obs (saved as obs - ref); (bins, levels), NaN: no data
        has = np.isfinite(b)
        nbins = has.sum(axis=0)
        with np.errstate(invalid='ignore'):
            bmean = np.where(nbins >= _MIN_BIN_SETS, np.nansum(np.where(has, b, 0), axis=0) / nbins, np.nan)
            babs = np.where(nbins >= _MIN_BIN_SETS, np.nansum(np.where(has, np.abs(b), 0), axis=0) / nbins, np.nan)
        unit = '°C' if V == 'T' else 'psu'
        ab.axvline(0, color='#999', lw=0.8)
        ab.plot(babs, depth, color='k', lw=1.3, label='mean |b_B| over bin sets')
        ab.plot(bmean, depth, color='k', lw=1.0, ls='--', label='mean b_B over bin sets (signed)')
        am.set_xlabel(f'{V}: ECCO mean term per bin set, M_k')
        ab.set_xlabel(f'{V}: offset b_B = mean(ref − obs), {unit}')
        am.set_title(f'{V}: mean term per bin set')
        ab.set_title(f'{V}: the offsets')
        am.legend(fontsize=7)
        ab.legend(fontsize=7)
        am.set_xlim(left=0)
        if V in nb:
            from matplotlib.ticker import FuncFormatter, MaxNLocator
            cax.plot(np.where(nb[V] > 0, nb[V], np.nan), depth, color=_V_COLOR[V], lw=1.1)
            cax.set_xlim(left=0)
            cax.xaxis.set_major_locator(MaxNLocator(3, integer=True))
            cax.xaxis.set_major_formatter(FuncFormatter(lambda x, _: f'{x / 1000:g}k' if x >= 1000 else f'{x:g}'))
        cax.tick_params(axis='x', labelsize=7, labelrotation=90)
        cax.set_xlabel('# bin sets')
        cax.set_title(f'{V}: |B_k|')
    ax0.set_ylim(dmax, 0)
    fig.suptitle(f'{source}: Analysis 04 — the ECCO mean term per bin set, and the offsets, vs depth (own bin means){ctl}',
                 fontsize=11)
    _savefig(fig, fig_dir / f'04_mean_term_per_bin_{source}.png')


# Analysis 01: depth bands for the count grid (upper edges, m): about 20 rows, finer near the surface
COUNT_GRID_BANDS = (10, 20, 50, 75, 100, 150, 200, 300, 400, 500, 700, 1000, 1250, 1500, 1750, 2000, 2500, 3000,
                    4000, 5000, 6500)


def _count_grid_figure(res, source, fig_dir, active_vars, ctl):
    """Analysis 01: a grid with time across (months) and depth bands down; each cell's color is the number of
    observations (values with weight > 0) of the class in that month and band, on a log scale; empty cells white.
    The same for every cost type (observations only)."""
    from matplotlib.colors import LogNorm
    depth = res['depth']
    edges = np.r_[0, COUNT_GRID_BANDS]
    band = np.searchsorted(edges, depth, side='left') - 1
    band = np.clip(band, 0, len(COUNT_GRID_BANDS) - 1)
    nb = len(COUNT_GRID_BANDS)
    fig = plt.figure(figsize=(7.2 * len(VARS) + 1.6, 6.2))
    gs = fig.add_gridspec(1, len(VARS) + 1, width_ratios=[1] * len(VARS) + [0.035], wspace=0.06)
    axes = [fig.add_subplot(gs[0, 0])]
    axes += [fig.add_subplot(gs[0, i], sharey=axes[0]) for i in range(1, len(VARS))]
    cax = fig.add_subplot(gs[0, -1])
    # one color scale and one time axis for every class (VIEWER_YEAR0 .. VIEWER_YEAR0 + VIEWER_N_BLOCKS), so the
    # figures of different classes compare by eye
    y0, y1 = VIEWER_YEAR0, VIEWER_YEAR0 + VIEWER_N_BLOCKS - 1
    im = None
    for ax, V in zip(axes, VARS):
        t = res['tdc'].get(V)
        ax.set_title(V)
        if t is None or not t['count'].size or V not in active_vars:
            ax.text(0.5, 0.5, f'no {V} data', ha='center', va='center', transform=ax.transAxes, color='#888')
            ax.set_xticks([]); continue
        ym, c = t['yyyymm'], t['count']
        keep = (ym // 100 >= y0) & (ym // 100 <= y1)
        ym, c = ym[keep], c[keep]
        nmon = (y1 - y0 + 1) * 12
        grid = np.zeros((nb, nmon))
        col = (ym // 100 - y0) * 12 + (ym % 100 - 1)
        for b in range(nb):
            grid[b, col] = c[:, band == b].sum(axis=1)
        grid[grid == 0] = np.nan
        im = ax.pcolormesh(y0 + np.arange(nmon + 1) / 12, np.arange(nb + 1), grid, cmap='viridis',
                           norm=LogNorm(vmin=1, vmax=1e5), shading='flat')
        ax.set_xlim(y0, y1 + 1)
        ax.set_xlabel('year')
        ax.grid(True, axis='x', color='white', alpha=0.4, lw=0.4)
    axes[0].set_ylim(nb, 0)
    axes[0].set_yticks(np.arange(nb) + 0.5)
    axes[0].set_yticklabels([f'{int(a)}–{int(b)} m' for a, b in zip(edges[:-1], edges[1:])], fontsize=7)
    axes[0].set_ylabel('depth band')
    for ax in axes[1:]:
        ax.tick_params(labelleft=False)
    if im is not None:
        cb = fig.colorbar(im, cax=cax, extend='max')
        cb.set_label('observations per month and band (log)', fontsize=9)
    else:
        cax.set_visible(False)
    fig.suptitle(f'{source}: Analysis 01 — number of observations per month and depth band '
                 f'(values with weight > 0){ctl}')
    _savefig(fig, fig_dir / f'01_obs_counts_time_depth_{source}.png',
             margins=dict(left=0.08, right=0.94, bottom=0.1, top=0.88))


# The three cost parts the report can show for maps (06) and zonal sections (07); file-name suffix
_PARTS = (('unsplit', ''), ('anomaly', '__anomaly'), ('mean', '__mean'))
_PART_TITLE = {'unsplit': 'total misfit per datum (not in ECCO\'s cost)', 'anomaly': 'ECCO anomaly term, per datum',
               'mean': 'ECCO mean term, per datum'}
_BIN_LAT = None


def _bin_lat():
    """Latitude of each geodesic bin's center (index 0 = bin 1), from paths.geodesic_bin_csv; None if
    that file isn't set or found."""
    global _BIN_LAT
    if _BIN_LAT is None:
        path = config_loader.get(config_loader.load(), 'paths.geodesic_bin_csv')
        if not path or not Path(path).exists():
            return None
        _BIN_LAT = np.loadtxt(path, delimiter=',')[:N_BINS, 1]
    return _BIN_LAT


def _binlev_from_cells(cell, csum, n, nd):
    """Sum over the year blocks of per-cell sums: (N_BINS + 1, nd) arrays of the summed cost and the data count
    per (bin, level); ``cell`` = (block * (N_BINS + 1) + bin) * nd + level."""
    bl = np.asarray(cell, np.int64) % ((N_BINS + 1) * nd)
    size = (N_BINS + 1) * nd
    return {'sum': np.bincount(bl, weights=np.asarray(csum, float), minlength=size).reshape(N_BINS + 1, nd),
            'n': np.bincount(bl, weights=np.asarray(n, float), minlength=size).reshape(N_BINS + 1, nd)}


def _binlev(res, V, part):
    """Per (bin, level), all years, true weights: summed cost and data count of ``part`` ('unsplit' or a split),
    from the per-cell viewer sums (in memory after an analysis, or read back by load_results)."""
    bl = res.setdefault('binlev', {})
    if (V, part) not in bl:
        v = res.get('viewer', {}).get((V, part))
        if not v or not v.get('keys'):
            return None
        bl[(V, part)] = _binlev_from_cells(v['keys'][0], v['sum'][0], v['n'][0], len(res['depth']))
    return bl[(V, part)]


def _zonal(res, V, part, core):
    """(N_LAT_BANDS, n_depths) zonal section, true weights, per datum of each (5-degree band, level), every part on
    the same footing: data and bin sets are put in a band by the latitude of their geodesic bin's center (so a bin
    set's mean term and its data are in the same band), and every part is summed over the band's bins and divided by
    the band's data at the level: the total misfit by all its data, the ECCO anomaly term and mean term by its split
    data (in a bin set), so anomaly + mean = ECCO's cost per datum of the band."""
    lat = _bin_lat()
    if lat is None:
        return None
    lb = _lat_band_idx(lat)                                         # band of bins 1..N_BINS
    bl = _binlev(res, V, 'unsplit' if part == 'unsplit' else core)
    if bl is None:
        return None
    n = np.zeros((N_LAT_BANDS, bl['n'].shape[1]))
    np.add.at(n, lb, bl['n'][1:])
    if part == 'mean':
        if CORE_SPLIT != 'own' or (V, 'true') not in res.get('meanterm', {}):
            return None
        cost = res['meanterm'][(V, 'true')].get('cost')
        if cost is None:
            return None
        c = cost[1:] if cost.shape[0] == N_BINS + 1 else cost       # (N_BINS, nd)
        num = np.zeros_like(n)
        np.add.at(num, lb, np.where(np.isfinite(c), c, 0.0))
    else:
        num = np.zeros_like(n)
        np.add.at(num, lb, bl['sum'][1:])
    with np.errstate(invalid='ignore', divide='ignore'):
        return np.where(n > 0, num / n, np.nan)


def _bin_part(res, V, part, core, j=None):
    """Per-bin values for map 06: cost per datum (unsplit or anomaly, true weights) or the mean term
    (mean over the bin's levels, or over the levels in depth band j)."""
    if part in ('unsplit', 'anomaly'):
        sp = 'unsplit' if part == 'unsplit' else core
        if j is None:
            return _binned(res, V, 'true', 'per_datum') if sp == 'unsplit' else \
                np.where(res[('a09', V, sp, 'true')]['count'] > 0, res[('a09', V, sp, 'true')]['per_datum'], np.nan)
        rb = res[('a09b', V, sp, 'true')]
        return np.where(rb['count'][j] > 0, rb['per_datum'][j], np.nan)
    if CORE_SPLIT != 'own' or (V, 'true') not in res.get('meanterm', {}):
        return None
    cost = res['meanterm'][(V, 'true')].get('cost')
    if cost is None:
        return None
    c = cost[1:] if cost.shape[0] == N_BINS + 1 else cost
    if j is not None:
        c = c[:, _band_index(res['depth']) == j]
    if not c.shape[1]:
        return np.full(N_BINS, np.nan)
    have = np.isfinite(c)
    with np.errstate(invalid='ignore'):
        return np.where(have.any(axis=1), np.where(have, c, 0).sum(axis=1) / have.sum(axis=1), np.nan)


_RASTERS = {}
# Global map: equal-area (Lambert cylindrical: a rectangle, so the left edge is one meridian), starting
# at the western tip of Australia (113.15°E). Polar maps: stereographic boxes whose edges reach
# _POLAR_EDGE_LAT (corners about 20° further), filled with data to the corners.
_MAP_LEFT_LON = 113.15
_POLAR_EDGE_LAT = 40.0


def _global_proj():
    import cartopy.crs as ccrs
    return ccrs.LambertCylindrical(central_longitude=_MAP_LEFT_LON + 180)


def _rasters():
    """Bin-id rasters for the three map views (global Equal Earth, north and south polar stereographic)."""
    if not _RASTERS:
        import cartopy.crs as ccrs
        bl = common.BinLookup()
        _RASTERS['global'] = bl.projected_raster('global', npix=2000, proj=_global_proj())
        for view in ('NH', 'SH'):
            _RASTERS[view] = bl.projected_raster(view, npix=1300, fill_box=_POLAR_EDGE_LAT)
    return _RASTERS


def _map_rects(y, h, size):
    """Axes rectangles for one row of maps of height ``h`` (figure fraction) at ``y``: the global map at
    its own 3.14:1 aspect, then two square polar maps."""
    fw, fh = size
    hin = h * fh                                   # row height in inches
    gw, pw = 3.14 * hin / fw, hin / fw             # widths as figure fractions
    gap = 0.012
    x0 = (1 - (gw + 2 * pw + 2 * gap)) / 2
    return [[x0, y, gw, h], [x0 + gw + gap, y, pw, h], [x0 + gw + pw + 2 * gap, y, pw, h]]


def _map_row(fig, rects, rasters, per_bin_full, norm, cmap, views):
    """Draw one row of three maps (global, north, south) of per-bin values."""
    import cartopy.feature as cfeature
    for rect, (view, proj, label) in zip(rects, views):
        raster, land, outside, extent = rasters[view]
        grid_a = raster['a']
        img = np.where(land | outside | (grid_a == 0), np.nan, per_bin_full[grid_a])
        ax = fig.add_axes(rect, projection=proj)
        ax.imshow(img, origin='lower', extent=extent, transform=proj, cmap=cmap, norm=norm, zorder=0,
                  interpolation='nearest')
        ax.add_feature(cfeature.LAND, color='lightgray', zorder=1)
        if view == 'global':
            ax.set_global()
        else:
            ax.set_extent(extent, crs=proj)
        ax.gridlines(linewidth=0.5, alpha=0.5, color='gray')
        ax.set_title(label, fontsize=9)


def _make_spatial_map(res, source, fig_dir, active_vars, lims, ctl=''):
    """Analyses 09 and 10: per-bin maps (global Equal Earth plus north and south polar stereographic), for
    the whole profile and for each depth band in MAP_DEPTH_BANDS. Per-datum maps (6) add a row with the
    number of profiles per bin."""
    try:
        import cartopy.crs as ccrs
    except ImportError:
        print('  [warn] cartopy not available; skipping spatial maps')
        return

    views = [('global', _global_proj(), 'Global (equal area)'),
             ('NH', ccrs.NorthPolarStereo(), f'North of about {_POLAR_EDGE_LAT:.0f}°N'),
             ('SH', ccrs.SouthPolarStereo(), f'South of about {_POLAR_EDGE_LAT:.0f}°S')]
    rasters = _rasters()
    bands = [(None, 'all depths', '')] + [(j, lab, f'__z{j}') for j, lab in enumerate(map_band_labels())]
    cmap = plt.get_cmap('YlOrRd')
    ncmap = plt.get_cmap('viridis')

    core = 'split_own' if CORE_SPLIT == 'own' else 'split'
    jobs = [('09', 'a09', 'total', 'final', 'total cost (sum over depth levels and profiles)', '', 'unsplit'),
            ('09', 'a09tw', 'total', 'final',
             'total cost, thickness weighted (sum over profiles of each profile\'s thickness-weighted mean)',
             '_thickness_weighted', 'unsplit')]
    jobs += [('10', None, None, 'true', _PART_TITLE[part], psfx, part) for part, psfx in _PARTS]
    for V in VARS:
        for an, key, field, wv, title, sfx, part in jobs:
            for j, blab, zs in bands:
                if j is not None and (key == 'a09tw' or part != 'unsplit'):
                    # whole profile only for the thickness-weighted map and for the split parts: the
                    # report's map explorer shows the split parts for any depth selection
                    continue
                path = fig_dir / f'{an}_spatial_{V}_{source}{sfx}{zs}.png'
                tt = f'{source}: Analysis {an} — {V} {title} per geodesic bin, {blab}{ctl}'
                two_rows = an == '10'
                size = (18, 8.9) if two_rows else (18, 5.0)
                if V not in active_vars:
                    _no_data_figure(path, size, V, tt)
                    continue
                if an == '10':
                    vals = _bin_part(res, V, part, core, j)
                    if vals is None:
                        _no_data_figure(path, size, V, tt + ' — not available')
                        continue
                elif j is None:
                    vals = _binned(res, V, wv, field, key)
                else:
                    rb = res[('a09b', V, 'unsplit', wv)]
                    vals = np.where(rb['count'][j] > 0, rb[field][j], np.nan)
                if j is None:
                    nprof = res[('a09tw', V, 'unsplit', 'true')]['count'] if ('a09tw', V, 'unsplit', 'true') in res \
                        else res[('a09', V, 'unsplit', 'true')]['count']
                else:
                    nprof = res[('a09b', V, 'unsplit', 'true')]['nprof'][j]
                lkey = ('a10' if an == '10' else key, V) + (() if j is None else (j,))
                if an == '10' and part == 'mean':
                    lkey = ('a10mean', V) + (() if j is None else (j,))
                vmax = lims.get(lkey) or lims.get(lkey[:2]) or _p98([vals])
                norm = mcolors.Normalize(0, vmax)
                fig = plt.figure(figsize=size)
                top_y, h = (0.6, 0.32) if two_rows else (0.24, 0.64)
                rects = _map_rects(top_y, h, size)
                _map_row(fig, rects, rasters, np.concatenate([[np.nan], vals]), norm, cmap, views)
                cb_y = 0.545 if two_rows else 0.10
                fig.colorbar(plt.cm.ScalarMappable(norm=norm, cmap=cmap),
                             cax=fig.add_axes([0.3, cb_y, 0.4, 0.018 if two_rows else 0.035]),
                             orientation='horizontal', label=f'{V} {title} ({wv})')
                if two_rows:
                    n = np.where(nprof > 0, nprof, np.nan).astype(float)
                    nlim = lims.get(('a10', 'nprof'), None)
                    nnorm = mcolors.LogNorm(*(nlim or (1, max(np.nanmax(n), 10))))
                    rects2 = _map_rects(0.125, 0.32, size)
                    _map_row(fig, rects2, rasters, np.concatenate([[np.nan], n]), nnorm, ncmap, views)
                    fig.colorbar(plt.cm.ScalarMappable(norm=nnorm, cmap=ncmap),
                                 cax=fig.add_axes([0.3, 0.075, 0.4, 0.017]), orientation='horizontal',
                                 label=f'number of {V} profiles in the bin ({blab})')
                fig.suptitle(tt, fontsize=11, y=0.985)
                _savefig(fig, path, margins=False, dpi=140)

# ---------------------------------------------------------------------------
# Comparing two models (the report's "compare A and B" tab): figures from two cost types' results
# ---------------------------------------------------------------------------
_CMP_COLOR = ('tab:blue', 'tab:orange')      # model A, model B


def _make_compare_figures(ra, rb, na, nb, source, fig_dir):
    """Figures comparing two models' costs for one obs class, into ``fig_dir`` (named as the analyses they
    compare, so the report shows them under the same tabs). Line plots get both models' lines on one plot (A
    blue, B orange); maps and zonal sections show B - A of the cost per datum (red: B fits worse, blue:
    better), on a scale centered on 0. Analyses where a comparison doesn't fit (01, 02, 04, 08, 09, 12, 13, 14) are left out."""
    depth = ra['depth']
    dmax = float(np.nanmax(depth)) * 1.05
    active = [V for V in VARS if np.isfinite(ra['a02'][V]['mean']).any()]
    if not active:
        return
    nv = len(VARS)
    core = 'split_own' if CORE_SPLIT == 'own' else 'split'
    tag = f' — {na} (blue) and {nb} (orange)'
    names = ((ra, na, _CMP_COLOR[0]), (rb, nb, _CMP_COLOR[1]))

    # 02 / 09: cost per datum against depth, true weights (02: also the mean term), both models
    for an, with_mean in (('03', True), ('05', False)):
        fig, axes, cax = _depth_figure(nv, 5, 6.5)
        for ax, V in _panels(axes, active):
            for r, name, col in names:
                c = r[('a03', V, 'unsplit', 'true')]['count']
                cs = r[('a03', V, core, 'true')]['count']                    # the split data (bin and offset)
                an_ = np.where(cs >= _MIN_DEPTH_COUNT, r[('a03', V, core, 'true')]['mean'], np.nan)
                if with_mean and (V, 'true') in r.get('meanterm', {}):     # per split datum of the level, as analysis 03
                    mt = np.where(cs >= _MIN_DEPTH_COUNT, mean_term_per_datum(r['meanterm'][(V, 'true')], cs), np.nan)
                    ax.plot(an_ + mt, depth, ls='-', color=col, lw=2.0, label=f'{name} ECCO cost (mean + anomaly)')
                    ax.plot(mt, depth, ls=':', color=col, lw=1.4, label=f'{name} {NAME_MEAN}')
                ax.plot(an_, depth, ls=(0, (6, 2)) if with_mean else '-', color=col, lw=1.1, label=f'{name} {NAME_ANOM}')
                if not with_mean and CORE_SPLIT == 'own' and (V, 'true') in r.get('meanterm', {}):
                    on = offset_n_per_datum(r['meanterm'][(V, 'true')], r[f'bias_count_{V}'], cs)
                    ax.plot(np.where(cs >= _MIN_DEPTH_COUNT, on, np.nan), depth, ls=':', color=col, lw=1.4,
                            label=f'{name} {NAME_OFFSET_N}')
                tot = np.where(c >= _MIN_DEPTH_COUNT, r[('a03', V, 'unsplit', 'true')]['mean'], np.nan)
                ax.plot(tot, depth, ls='--', color=col, alpha=0.6, lw=1.0, label=f'{name} {NAME_TOTAL}')
            ax.set_xlabel(f'{V} cost per datum, (misfit/σ)², true weights')
            ax.set_ylabel('Depth (m)') if ax is axes[0] else None
            ax.set_title(V); ax.legend(fontsize=7); ax.set_xlim(left=0)
        _count_panel(cax, {V: ra[('a03', V, 'unsplit', 'true')]['count'] for V in active}, depth, None)
        axes[0].set_ylim(dmax, 0)
        fig.suptitle(f'{source}: Analysis {an} compared — cost per datum vs depth{tag}', fontsize=11)
        _savefig(fig, fig_dir / f'{an}_cost_depth_{source}.png')

    # 03: cost per datum against time, both models
    fig, axes = plt.subplots(nv, 1, figsize=(10, 3.5 * nv + 1), sharex=True, squeeze=False)
    axes = axes.flatten()
    for ax, V in _panels(axes, active):
        for r, name, col in names:
            for sp, ls, lab in ((core, '-', NAME_ANOM), ('unsplit', '--', NAME_TOTAL)):
                t = r[('a07', V, sp, 'true')]
                if len(t['yyyymm']):
                    ax.plot(_decimal_year(t['yyyymm']), t['mean_per_datum'], ls=ls, color=col, lw=1.0, label=f'{name} {lab}')
        ax.set_ylabel(f'{V} cost per datum'); ax.legend(fontsize=7, ncol=2); ax.set_ylim(bottom=0)
    axes[-1].set_xlabel('Year')
    fig.suptitle(f'{source}: Analysis 07 compared — cost per datum vs time (true weights){tag}')
    _savefig(fig, fig_dir / f'07_cost_per_datum_time_{source}.png')

    # 10: by depth range, both models side by side (the total misfit)
    fig, axes = plt.subplots(1, nv, figsize=(5 * nv + 1, 5), squeeze=False)
    axes = axes.flatten(); x = np.arange(N_DEPTH_RANGES)
    for ax, V in _panels(axes, active):
        for i, (r, name, col) in enumerate(names):
            ax.bar(x + (i - 0.5) * 0.38, r[('a06', V, 'unsplit', 'true')], 0.38, color=col, label=f'{name} {NAME_TOTAL}', alpha=0.85)
        ax.set_xticks(x); ax.set_xticklabels(DEPTH_RANGE_LABELS, rotation=30, ha='right', fontsize=8)
        ax.set_ylabel(f'{V} cost per datum (true weights)'); ax.set_title(V); ax.legend(fontsize=7)
    fig.suptitle(f'{source}: Analysis 06 compared — cost per datum by depth range{tag}')
    _savefig(fig, fig_dir / f'06_depth_ranges_{source}.png')

    # 07: zonal mean, B - A
    lat_centers = (LAT_EDGES[:-1] + LAT_EDGES[1:]) / 2
    for V in VARS:
        for part, psfx in _PARTS:
            path = fig_dir / f'11_zonal_{V}_{source}{psfx}.png'
            tt = f'{source}: Analysis 11 compared — zonal mean {V} {_PART_TITLE[part]}: {nb} − {na}'
            za, zb = (_zonal(ra, V, part, core) if V in active else None), (_zonal(rb, V, part, core) if V in active else None)
            if za is None or zb is None:
                _no_data_figure(path, (11, 6), V, tt + ' — not available'); continue
            d = zb - za
            vmax = _p98([np.abs(d)]) or 1
            fig, ax = plt.subplots(figsize=(11, 6))
            im = ax.contourf(lat_centers, depth, d.T, levels=np.linspace(-vmax, vmax, 21), cmap='RdBu_r', extend='both')
            ax.set_ylim(dmax, 0); ax.set_xlim(LAT_EDGES[0], LAT_EDGES[-1])
            plt.colorbar(im, ax=ax, label=f'{nb} − {na}: red = {nb} fits worse, blue = better', pad=0.02)
            ax.set_xlabel('Latitude (°N)'); ax.set_ylabel('Depth (m)')
            fig.suptitle(tt); _savefig(fig, path)

    # 06: per-bin cost per datum maps, B - A (all depths and each depth band; unsplit, anomaly, mean term)
    try:
        import cartopy.crs as ccrs
    except ImportError:
        return
    views = [('global', _global_proj(), 'Global (equal area)'),
             ('NH', ccrs.NorthPolarStereo(), f'North of about {_POLAR_EDGE_LAT:.0f}°N'),
             ('SH', ccrs.SouthPolarStereo(), f'South of about {_POLAR_EDGE_LAT:.0f}°S')]
    rasters = _rasters()
    bands = [(None, 'all depths', '')] + [(j, lab, f'__z{j}') for j, lab in enumerate(map_band_labels())]
    cmap = plt.get_cmap('RdBu_r')
    for V in VARS:
        for part, psfx in _PARTS:
            for j, blab, zs in bands:
                if j is not None and part != 'unsplit':
                    continue
                path = fig_dir / f'10_spatial_{V}_{source}{psfx}{zs}.png'
                tt = f'{source}: Analysis 10 compared — {V} {_PART_TITLE[part]} per geodesic bin, {blab}: {nb} − {na}'
                size = (18, 5.0)
                va = _bin_part(ra, V, part, core, j) if V in active else None
                vb = _bin_part(rb, V, part, core, j) if V in active else None
                if va is None or vb is None:
                    _no_data_figure(path, size, V, tt + ' — not available'); continue
                d = vb - va
                vmax = _p98([np.abs(d)]) or 1
                norm = mcolors.Normalize(-vmax, vmax)
                fig = plt.figure(figsize=size)
                _map_row(fig, _map_rects(0.24, 0.64, size), rasters, np.concatenate([[np.nan], d]), norm, cmap, views)
                fig.colorbar(plt.cm.ScalarMappable(norm=norm, cmap=cmap), cax=fig.add_axes([0.3, 0.10, 0.4, 0.035]),
                             orientation='horizontal', label=f'{V} {_PART_TITLE[part]}: {nb} − {na} (red: {nb} fits worse)')
                fig.suptitle(tt, fontsize=11, y=0.985)
                _savefig(fig, path, margins=False, dpi=140)


def make_comparisons(out_dir, sources=None):
    """For an analysis folder with two or more models, the comparison figures of the first two:
    ``<class>/figures/compare_<A>_<B>/`` (the report shows them as a cost type of their own)."""
    out_dir = Path(out_dir)
    meta = json.loads((out_dir / 'meta.json').read_text())
    mods = [ct for ct in meta['cost_types'] if ct != 'vs_clim']
    if len(mods) < 2:
        return None
    a, b = mods[:2]
    na, nb = a[3:], b[3:]
    for src in meta['sources']:
        if sources and src not in sources:
            continue
        fa = sorted((out_dir / src).glob(f'analysis_{src}_*_{a}.nc')); fb = sorted((out_dir / src).glob(f'analysis_{src}_*_{b}.nc'))
        if not fa or not fb:
            continue
        _make_compare_figures(load_results(fa[-1]), load_results(fb[-1]), na, nb, src, out_dir / src / 'figures' / f'compare_{na}_{nb}')
        print(f'  {src}: comparison figures ({na} vs {nb}) done')
    meta['comparisons'] = [f'compare_{na}_{nb}']
    (out_dir / 'meta.json').write_text(json.dumps(meta, indent=2))
    return f'compare_{na}_{nb}'


# ---------------------------------------------------------------------------
# Orchestration
# ---------------------------------------------------------------------------

def _source_files(source, files, run_dir, models):
    """Model-equivalent indexes for one obs class, and a loader that attaches them to each file:
    ``fd['estims'][name][V]`` for every model in ``models`` ({name: folder})."""
    idx = {name: EstimIndex(d, run_dir) for name, d in models.items()}
    for name, ix in idx.items():
        found = sum(1 for f in files if (Path(models[name]) / (Path(f).stem + '_model.nc')).exists() or Path(f).name in ix.map)
        print(f'    {source}: {name} model equivalents for {found} of {len(files)} files')

    def load(f):
        fd = _load_file(f)
        if fd is None:
            return None
        fd['estims'] = {}
        for name, ix in idx.items():
            e = ix.get(f, fd['n'], fd['depth'].size)
            fd['estims'][name] = {V: (None if e is None or e[V] is None else np.where(e[V] == -9999, np.nan, e[V]))
                                  for V in VARS}
        return fd
    return load


def _progress(i):
    if (i + 1) % 50 == 0:
        print(f' {i+1}', end='', flush=True)


# ---------------------------------------------------------------------------
# Per-bin time series files (written by run() as a third pass)
# ---------------------------------------------------------------------------

_TS_FORMAT = 1   # file format version written to index.json

_TS_REC_DTYPE = np.dtype([
    ('ymd',       '<i4'),   # YYYYMMDD
    ('depth_idx', 'u1'),    # depth level index (0–96)
    ('obs',       '<f4'),   # observed value (°C or psu)
    ('ref_clim',  '<f4'),   # climatology reference
    ('ref_model', '<f4'),   # model equivalent (NaN if unavailable)
])  # 17 bytes per record


def _ymd_to_decimal_year(ymd_arr):
    """YYYYMMDD int32 array → decimal year (float64), approximate to ±0.003."""
    ymd = np.asarray(ymd_arr, dtype=np.float64)
    y = ymd // 10000
    m = (ymd % 10000) // 100
    return y + (m - 0.5) / 12.0


def _lombscargle_monthly(ymd, vals, nterms=2, min_points=24):
    """Fit a 1-year LombScargle seasonal cycle; return 12 float32 monthly values (Jan–Dec).
    Returns 12 NaNs when fewer than min_points finite values are available."""
    try:
        from astropy.timeseries import LombScargle
    except ImportError:
        return np.full(12, np.nan, dtype=np.float32)
    vals = np.asarray(vals, dtype=np.float64)
    valid = np.isfinite(vals)
    if valid.sum() < min_points:
        return np.full(12, np.nan, dtype=np.float32)
    t = _ymd_to_decimal_year(ymd)[valid]
    v = vals[valid]
    ls = LombScargle(t, v, nterms=nterms, fit_mean=True)
    t_monthly = (np.arange(12) + 0.5) / 12.0   # mid-month fractional year
    return ls.model(t_monthly, 1.0).astype(np.float32)


def _write_bin_ts_file(path, T_recs, S_recs, ls_fits):
    """Write one bin's gzip-compressed binary timeseries file.

    Layout (all little-endian):
      uint32  n_T
      uint32  n_S
      n_T × _TS_REC_DTYPE  (T records sorted by ymd)
      n_S × _TS_REC_DTYPE  (S records sorted by ymd)
      6 × 12 × float32     (LombScargle fits: T_obs, T_clim, T_model, S_obs, S_clim, S_model)
    """
    parts = []
    n_T = len(T_recs['ymd']) if T_recs is not None else 0
    n_S = len(S_recs['ymd']) if S_recs is not None else 0
    parts.append(np.array([n_T, n_S], dtype='<u4').tobytes())
    for recs in (T_recs, S_recs):
        if recs is not None and len(recs['ymd']):
            arr = np.zeros(len(recs['ymd']), dtype=_TS_REC_DTYPE)
            arr['ymd']       = recs['ymd']
            arr['depth_idx'] = recs['depth_idx']
            arr['obs']       = recs['obs']
            arr['ref_clim']  = recs['ref_clim']
            arr['ref_model'] = recs['ref_model']
            parts.append(arr.tobytes())
    for V in VARS:
        for key in ('obs', 'clim', 'model'):
            curve = ls_fits.get(V, {}).get(key, np.full(12, np.nan, np.float32))
            parts.append(np.asarray(curve, dtype='<f4').tobytes())
    Path(path).write_bytes(gzip.compress(b''.join(parts), 6))


def _write_timeseries(src, loader, files, models, out_dir, t0):
    """Third pass: write per-bin observation + model time series files for one obs class.

    Reads every file once to collect per-datum (ymd, depth_idx, obs, ref_clim, ref_model)
    for all weighted data points (w > 0), groups by bin, computes a LombScargle seasonal-cycle
    fit per bin, and writes one gzip-compressed binary per bin that has data, plus a JSON index.

    Output: ``out_dir/timeseries/{bin_id:05d}.bin`` and ``out_dir/timeseries/index.json``.
    """
    out_ts = Path(out_dir) / 'timeseries'
    out_ts.mkdir(exist_ok=True)

    model_name = next(iter(models), None)   # first model ('model' = V4r6, etc.)
    has_model = model_name is not None

    # Per-variable flat-array buffers: list of small arrays, one chunk per file
    bufs = {V: {k: [] for k in ('ymd', 'depth_idx', 'obs', 'ref_clim', 'ref_model', 'bin')}
            for V in VARS}

    print(f'  {src}: timeseries', end='', flush=True)
    for i, f in enumerate(files):
        fd = loader(f)
        if fd is None:
            _progress(i)
            continue
        bin_a = fd.get('bin_a')
        if bin_a is None:
            _progress(i)
            continue
        valid_bin = (bin_a >= 1) & (bin_a <= N_BINS)
        bi_safe = np.clip(bin_a, 0, N_BINS).astype(np.uint16)
        excluded = _in_excluded_area(fd['lon'], fd['lat']) if has_model else None

        for V in VARS:
            val  = fd.get(f'val_{V}')
            w    = fd.get(f'w_{V}')
            clim = fd.get(f'clim_{V}')
            if val is None or w is None or clim is None:
                continue
            ok = (~_is_fill_value(val) & ~_is_fill_weight(w) & (w > 0) &
                  valid_bin[:, None] & ~_is_fill_value(clim))
            if not ok.any():
                continue
            rows, cols = np.where(ok)
            # model ref: build a 2D array (NaN where excluded, model=0, or no model), then index by ok
            ref_model_2d = np.full(val.shape, np.nan, dtype=np.float32)
            if has_model and fd.get('estims') and model_name in fd['estims']:
                e = fd['estims'][model_name].get(V)
                if e is not None:
                    valid_e = np.isfinite(e) & (e != 0)
                    if excluded is not None:
                        valid_e &= ~excluded[:, None]
                    ref_model_2d = np.where(valid_e, e, np.nan).astype(np.float32)
            ref_model = ref_model_2d[ok].astype(np.float32)
            b = bufs[V]
            b['ymd'].append(fd['ymd'][rows].astype(np.int32))
            b['depth_idx'].append(cols.astype(np.uint8))
            b['obs'].append(val[ok].astype(np.float32))
            b['ref_clim'].append(clim[ok].astype(np.float32))
            b['ref_model'].append(ref_model)
            b['bin'].append(bi_safe[rows])
        _progress(i)
    print()

    # Concatenate all chunks into sorted flat arrays
    flat = {}
    for V in VARS:
        b = bufs[V]
        if not b['ymd']:
            flat[V] = None
            continue
        f_dict = {k: np.concatenate(b[k]) for k in b}
        order = np.argsort(f_dict['bin'], kind='stable')
        flat[V] = {k: v[order] for k, v in f_dict.items()}

    # Group by bin
    per_bin = {V: {} for V in VARS}
    for V in VARS:
        if flat[V] is None:
            continue
        unique_bins, starts, counts = np.unique(flat[V]['bin'],
                                                return_index=True, return_counts=True)
        for b_id, start, cnt in zip(unique_bins.tolist(), starts.tolist(), counts.tolist()):
            per_bin[V][b_id] = {k: v[start:start + cnt]
                                for k, v in flat[V].items() if k != 'bin'}

    # Write one binary file per bin that has any data
    all_bin_ids = sorted(set(per_bin['T'].keys()) | set(per_bin['S'].keys()))
    for b_id in all_bin_ids:
        T_recs = per_bin['T'].get(b_id)
        S_recs = per_bin['S'].get(b_id)
        ls_fits = {}
        for V, recs in (('T', T_recs), ('S', S_recs)):
            if recs is not None:
                ls_fits[V] = {
                    'obs':   _lombscargle_monthly(recs['ymd'], recs['obs']),
                    'clim':  _lombscargle_monthly(recs['ymd'], recs['ref_clim']),
                    'model': _lombscargle_monthly(recs['ymd'], recs['ref_model']),
                }
            else:
                ls_fits[V] = {k: np.full(12, np.nan, np.float32) for k in ('obs', 'clim', 'model')}
        _write_bin_ts_file(out_ts / f'{b_id:05d}.bin', T_recs, S_recs, ls_fits)

    index = {'format': _TS_FORMAT, 'has_model': has_model, 'model_name': model_name,
             'bins': all_bin_ids}
    (out_ts / 'index.json').write_text(json.dumps(index))
    print(f'  {src}: {len(all_bin_ids)} bins with timeseries ({_time.time() - t0:.0f}s)')


def run(run_dir, out_dir, sources=None, estim_dir=None, estim_dir_b=None, n_workers=None, models=None):
    """Compute all standard analyses for every obs class (source) in ``run_dir``.

    Pass 1 reads every file once: unsplit costs, each class's own bias sums, and sums per
    (geodesic bin, depth) pooled over **all** obs classes (as ECCO's ``cost_profiles.F``).
    Pass 2 reads each file again for the two split costs: ``split`` (the pooled, Fortran-style
    mean removed) and ``split_own`` (the class's own mean removed). Results are per obs class.
    The pooled means come from the obs classes processed, so ``sources`` changes ``split``.

    Parameters
    ----------
    run_dir : str or Path
        Processed run directory (or its yearly/ sub-folder).
    out_dir : str or Path
        Output directory.
    sources : list of str, optional
        Only these sources.  Default: all.
    estim_dir : str or Path, optional
        Directory with ``<name>_model.nc`` model equivalents (enables vs_model cost).
    estim_dir_b : str or Path, optional
        Second model-equivalent directory (enables vs_run_b cost).
    n_workers : int, optional
        Unused (kept for the command line); the passes run serially.

    Returns
    -------
    Path
        The output directory.
    """
    global CLIM_YEARS
    run_dir = common.yearly_dir(run_dir)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    CLIM_YEARS = clim_years(run_dir)

    # the models to compare with: {name: model-equivalent folder}; the older arguments map to 'model' / 'run_b'
    models = dict(models or {})
    if estim_dir:
        models.setdefault('model', estim_dir)
    if estim_dir_b:
        models.setdefault('run_b', estim_dir_b)
    cost_types = ['vs_clim'] + [f'vs_{name}' for name in models]

    groups = {}
    for f in sorted(run_dir.rglob('*.nc')):
        src, _ = common.classify(f, run_dir)
        if sources and src not in sources:
            continue
        groups.setdefault(src, []).append(f)
    if not groups:
        print('No files found.')
        return out_dir

    t0 = _time.time()
    print(f'Run: {run_dir}\nOut: {out_dir}')
    print(f'{sum(map(len, groups.values()))} files across {len(groups)} sources')
    print(f'Cost types: {cost_types}')

    depth = None
    for files in groups.values():
        for f in files:
            fd = _load_file(f)
            if fd is not None and fd.get('depth') is not None:
                depth = fd['depth'].astype(np.float32)
                break
        if depth is not None:
            break
    n_d = len(depth)
    loaders = {src: _source_files(src, files, run_dir, models) for src, files in groups.items()}

    accs = {src: {ct: _new_acc(n_d) for ct in cost_types} for src in groups}
    pooled = {ct: _new_pooled(n_d) for ct in cost_types}

    print('Pass 1 (unsplit, bin means over all obs classes)')
    for src, files in sorted(groups.items()):
        print(f'  {src}:', end='', flush=True)
        for i, f in enumerate(files):
            fd = loaders[src](f)
            if fd is None:
                continue
            if fd['depth'].size != n_d or not np.array_equal(fd['depth'], depth):
                raise ValueError(f'{f}: depth levels differ from the other files')
            for ct in cost_types:
                _accumulate_file(accs[src][ct], fd, ct, 'unsplit', pooled=pooled[ct])
            _progress(i)
        print()

    stats = {ct: _pooled_stats(pooled[ct]) for ct in cost_types}
    for ct in cost_types:
        print(f'  {ct}: ECCO mean term T {stats[ct]["T"]["mean_cost"]:.6E} ({stats[ct]["T"]["mean_count"]} terms), '
              f'S {stats[ct]["S"]["mean_cost"]:.6E} ({stats[ct]["S"]["mean_count"]} terms)')

    print('Pass 2 (split: pooled mean and own-class mean removed)')
    for src, files in sorted(groups.items()):
        own = {}
        for ct in cost_types:
            own[ct] = {}
            for V in VARS:
                s_, c_ = accs[src][ct][f'bias_sum_{V}'], accs[src][ct][f'bias_count_{V}']
                with np.errstate(invalid='ignore'):
                    own[ct][V] = np.where(c_ > 0, s_ / c_, np.nan)
        print(f'  {src}:', end='', flush=True)
        for i, f in enumerate(files):
            fd = loaders[src](f)
            if fd is None:
                continue
            for ct in cost_types:
                biases = {'split': {V: stats[ct][V]['bias'] for V in VARS}, 'split_own': own[ct]}
                _accumulate_file(accs[src][ct], fd, ct, 'split', biases=biases)
            _progress(i)
        print()

    run_ts_name = common.run_timestamp(run_dir)
    for src in sorted(groups):
        results = {ct: _finalize(accs[src][ct], depth) for ct in cost_types}
        for ct in cost_types:
            results[ct]['pooled'] = stats[ct]
        lims = _shared_limits(results)
        for ct, res in results.items():
            out_nc = out_dir / src / f'analysis_{src}_{run_ts_name}_{ct}.nc'
            _write_nc(res, src, run_ts_name, out_nc, [ct], pooled_sources=sorted(groups))
            _make_figures(res, src, out_dir / src / 'figures' / ct, lims, ct)
        print(f'  {src}: figures done ({_time.time() - t0:.0f}s)')

    print('Pass 3 (per-bin time series)')
    for src, files in sorted(groups.items()):
        _write_timeseries(src, loaders[src], files, models, out_dir / src, t0)

    meta = {
        'run': str(run_dir), 'out': str(out_dir),
        'sources': sorted(groups.keys()),
        'cost_types': cost_types,
        'models': {name: str(d) for name, d in models.items()},
        'model_excluded_areas': list(MODEL_EXCLUDED_AREAS),
        'split_pooled_over': sorted(groups.keys()),
        'core_split': CORE_SPLIT,
        'clim_years': list(CLIM_YEARS),
        'ecco_mean_term': {ct: {V: {'cost': stats[ct][V]['mean_cost'], 'count': stats[ct][V]['mean_count']}
                                for V in VARS} for ct in cost_types},
        'created': datetime.datetime.now().isoformat(timespec='seconds'),
    }
    (out_dir / 'meta.json').write_text(json.dumps(meta, indent=2))
    make_comparisons(out_dir, sources)
    print(f'All done in {_time.time() - t0:.0f}s → {out_dir}')
    return out_dir


def load_results(path):
    """Rebuild the in-memory results of one obs class and cost type from its saved NetCDF
    (what ``_make_figures`` needs), so figures can be redrawn without recomputing."""
    with netCDF4.Dataset(path) as nc:
        nc.set_auto_mask(False)
        g = lambda name: np.asarray(nc[name][:])
        depth = g('depth_m').astype(np.float32)
        months = g('yyyymm').astype(np.int32)
        res = {'depth': depth,
               'a02': {V: {'mean': g(f'a02_{V}_mean_depth').astype(float),
                           'count': g(f'a02_{V}_count_depth')} for V in VARS}}
        top = depth <= DEPTH_RANGE_BOUNDS[-1]
        res['tdc'] = {V: {'yyyymm': g(f'tdc_{V}_yyyymm').astype(np.int32), 'count': g(f'tdc_{V}_count')}
                      for V in VARS if f'tdc_{V}_count' in nc.variables}
        res['binlev'] = {}
        for V in VARS:
            for part in SPLIT_MODES:
                if f'viewer__{V}__{part}__cell' in nc.variables:
                    res['binlev'][(V, part)] = _binlev_from_cells(
                        g(f'viewer__{V}__{part}__cell'), g(f'viewer__{V}__{part}__sum'), g(f'viewer__{V}__{part}__n'),
                        len(depth))
        # the own-class offsets, saved as mean(V - ref) per (bin, level), and their data counts (analysis 04)
        res['bias'] = {V: np.vstack([np.full((1, len(depth)), np.nan), g(f'bias_own_{V}').astype(float)])
                       for V in VARS if f'bias_own_{V}' in nc.variables}
        for V in res['bias']:
            res[f'bias_count_{V}'] = np.vstack([np.zeros((1, len(depth)), np.int64), g(f'bias_own_count_{V}')])
        res['meanterm'] = {}
        for V in VARS:
            for wv in WEIGHT_VERS:
                if f'meanterm__{V}__{wv}__mean_depth' in nc.variables:
                    res['meanterm'][(V, wv)] = {'per_depth': g(f'meanterm__{V}__{wv}__mean_depth').astype(float),
                                                'nbins': g(f'meanterm__{V}__{wv}__nbins_depth'),
                                                'cost': g(f'meanterm__{V}__{wv}__by_bin_depth').astype(float)}
        for V in VARS:
            for sp in SPLIT_MODES:
                for wv in WEIGHT_VERS:
                    k = (V, sp, wv)
                    pfx = f'a__{V}__{sp}__{wv}'
                    res[('a03', *k)] = {'mean': g(f'a03__{pfx}__mean_depth').astype(float),
                                        'count': g(f'a03__{pfx}__count_depth')}
                    m3 = g(f'a07__{pfx}__mean_per_datum_time').astype(float)
                    t4 = g(f'a08__{pfx}__total_cost_time').astype(float)
                    if f'a07__{pfx}__count_time' in nc.variables:
                        c3 = g(f'a07__{pfx}__count_time')
                    else:   # files written before the counts were saved: total / mean
                        with np.errstate(invalid='ignore', divide='ignore'):
                            c3 = np.where(m3 > 0, np.rint(t4 / m3), 0).astype(np.int64)
                    have = np.isfinite(m3)
                    res[('a07', *k)] = {'yyyymm': months[have], 'mean_per_datum': m3[have], 'count': c3[have]}
                    res[('a08', *k)] = {'yyyymm': months[have], 'total': t4[have], 'count': c3[have]}
                    res[('a09', *k)] = {'total': g(f'a09__{pfx}__integrated_by_bin').astype(float),
                                        'per_datum': g(f'a10__{pfx}__per_datum_by_bin').astype(float),
                                        'count': g(f'a09__{pfx}__count_bin')}
                    if f'a09b__{pfx}__total_band_bin' in nc.variables:
                        tb = g(f'a09b__{pfx}__total_band_bin').astype(float)
                        cb = g(f'a09b__{pfx}__count_band_bin')
                        with np.errstate(invalid='ignore', divide='ignore'):
                            res[('a09b', *k)] = {'total': tb, 'per_datum': np.where(cb > 0, tb / cb, np.nan),
                                                 'count': cb, 'nprof': g(f'a09b__{pfx}__nprof_band_bin')}
                    if f'a09tw__{pfx}__thickness_weighted_by_bin' in nc.variables:
                        res[('a09tw', *k)] = {'total': g(f'a09tw__{pfx}__thickness_weighted_by_bin').astype(float),
                                              'count': g(f'a09tw__{pfx}__profiles_bin')}
                    res[('a11', *k)] = {'mean': g(f'a11__{pfx}__zonal_mean_depth').astype(float)}
                    res[('a12', *k)] = g(f'a12__{pfx}__histogram').astype(float)
                    res[('a06', *k)] = g(f'a06__{pfx}__by_depth_range').astype(float)
                    for pe in PERIODS:
                        name = f'a13__{pfx}__{pe}__mean_depth'
                        if name not in nc.variables:
                            continue
                        m = g(name).astype(float)
                        c = g(f'a13__{pfx}__{pe}__count_depth')
                        n = c[top].sum()
                        res[('a13', *k, pe)] = {'mean': m, 'count': c,
                                                'mean_0_2000': float(np.nansum(m[top] * c[top]) / n) if n else np.nan}
    return res


def replot(out_dir, sources=None):
    """Redraw every figure of a ``profile-analyze`` output folder from its saved NetCDF files
    (minutes, instead of re-reading the run). Uses the cost types and climatology years in meta.json."""
    global CLIM_YEARS
    out_dir = Path(out_dir)
    meta = json.loads((out_dir / 'meta.json').read_text())
    CLIM_YEARS = tuple(meta.get('clim_years', CLIM_YEARS))
    t0 = _time.time()
    for src in meta['sources']:
        if sources and src not in sources:
            continue
        results = {}
        for ct in meta['cost_types']:
            f = sorted((out_dir / src).glob(f'analysis_{src}_*_{ct}.nc'))
            if f:
                results[ct] = load_results(f[-1])
        if not results:
            continue
        lims = _shared_limits(results)
        for ct, res in results.items():
            _make_figures(res, src, out_dir / src / 'figures' / ct, lims, ct)
        print(f'  {src}: figures redrawn ({_time.time() - t0:.0f}s)')
    meta['core_split'] = CORE_SPLIT
    (out_dir / 'meta.json').write_text(json.dumps(meta, indent=2))
    make_comparisons(out_dir, sources)
    print(f'Replotted {out_dir} in {_time.time() - t0:.0f}s (core split: {CORE_SPLIT})')
    return out_dir


def cli(argv=None):
    """CLI entry point (``ecco-insitu profile-analyze``)."""
    global CORE_SPLIT
    p = argparse.ArgumentParser(
        description='Compute profile analyses (T/S profiles, cost distributions) '
                    'for each obs class in a processed run.')
    p.add_argument('--run', help='Processed run directory (or its yearly/ sub-folder); not needed with --replot')
    p.add_argument('--out', required=True, help='Output directory')
    p.add_argument('--sources', nargs='*', default=None,
                   help='Obs classes to process (default: all)')
    p.add_argument('--model-equivalents', default=None, dest='estim_dir',
                   help='Dir with <name>_model.nc files for vs-model cost')
    p.add_argument('--run-b', default=None, dest='estim_dir_b',
                   help='Second model-equivalent dir for vs-run-B cost')
    p.add_argument('--model', action='append', default=[], metavar='NAME=DIR',
                   help='a model to compare with: its name (the cost type is vs_NAME) and its model-equivalent folder; '
                        'repeatable, e.g. --model V4r6=<dir> --model V5r1=<dir>')
    p.add_argument('-n', type=int, default=None,
                   help='Parallel workers (default: 1)')
    p.add_argument('--compare-only', action='store_true',
                   help='Only (re)draw the figures comparing the first two models in --out')
    p.add_argument('--replot', action='store_true',
                   help='Only redraw the figures in --out from its saved NetCDF files (no recomputing)')
    p.add_argument('--split', choices=('own', 'pooled'), default=None,
                   help=f"bin means for the split in the core figures: 'own' (each obs class's own, the "
                        f"default since 2026-10-29) or 'pooled' (all classes, as cost_profiles.F); "
                        f"default {CORE_SPLIT}")
    a = p.parse_args(argv)
    if a.split:
        CORE_SPLIT = a.split
    if a.compare_only:
        make_comparisons(a.out, a.sources)
        return
    if a.replot:
        replot(a.out, a.sources)
        return
    if not a.run:
        p.error('--run is required (unless --replot)')
    models = {}
    for m in a.model:
        if '=' not in m:
            p.error(f'--model {m!r}: expected NAME=DIR')
        name, d = m.split('=', 1)
        if not re.fullmatch(r'[A-Za-z0-9]+', name):
            p.error(f'--model name {name!r}: letters and digits only (it becomes the cost type vs_{name})')
        models[name] = d
    run(a.run, a.out, a.sources, a.estim_dir, a.estim_dir_b, a.n, models=models)
