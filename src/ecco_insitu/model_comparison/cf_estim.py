"""
**Work in progress** (see :mod:`ecco_insitu.model_comparison`). Model equivalents ``prof_Testim`` /
``prof_Sestim`` from any model's monthly-mean output in CF NetCDF on a regular lon/lat grid: the path for a model
that isn't on an MITgcm LLC grid (for those, use ``ecco-insitu monthly-estim``).

For every profile file, the model's temperature and salinity are sampled at the profile's position, month and
depths, and written to ``<name>_model.nc`` in the layout ``ecco-insitu monthly-estim`` writes, so
``profile-analyze --model NAME=DIR`` takes it unchanged.

The input: one or more CF NetCDF files with

- 1-D ``lon`` (degrees east, -180..180 or 0..360), ``lat`` (degrees north), ``depth`` (m, positive down: level
  centers) and ``time`` (CF units and calendar, one record per month);
- ``thetao`` (potential temperature, °C) and ``so`` (salinity, psu), dimensions (time, depth, lat, lon), NaN or
  the fill value on land. Other names: ``--temp`` and ``--salt``.

How each value is made:

- **Cell:** the grid cell containing the profile (``prof_lon`` / ``prof_lat``); if that cell is land at the
  surface, the nearest wet cell (great-circle distance over cell centers).
- **Month:** the record whose time falls in the profile's calendar month (``prof_YYYYMMDD``).
- **Depth:** as :func:`~ecco_insitu.model_comparison.monthly_estim.vertical_weights` (MITgcm ``profiles_interp.F``):
  linear between the two levels around the depth when the deeper one has a value; the shallowest level's value
  above it; the deepest level's value down to half a level below it; otherwise none. Level faces are the midpoints
  between centers.
- **Missing:** -9999 (no model value).

Usage::

    ecco-insitu cf-estim --fields <file or folder of CF NetCDF> --data <dir of profile .nc> --out <dir> [-n 4]
"""
import argparse
import glob
import os
import sys
from concurrent.futures import ProcessPoolExecutor

import netCDF4
import numpy as np

from ecco_insitu.model_comparison.monthly_estim import FILL, vertical_weights


def _paths(fields):
    return sorted(glob.glob(os.path.join(fields, '*.nc'))) if os.path.isdir(fields) else [fields]


def read_cf_grid(fields, temp='thetao'):
    """The fields' grid: ``lon`` (sorted, -180..180), ``lat``, depth centers ``zc`` and faces ``zf`` (m, down),
    the wet mask per level from the first record ((nz, nlat, nlon)), and {yyyymm: (path, record)} for every
    monthly record of the files. ``order`` maps the files' longitudes onto the sorted ones."""
    recs, grid = {}, None
    for p in _paths(fields):
        with netCDF4.Dataset(p) as ds:
            t = ds['time']
            dates = netCDF4.num2date(t[:], t.units, getattr(t, 'calendar', 'standard'))
            for r, d in enumerate(dates):
                key = d.year * 100 + d.month
                if key in recs:
                    raise ValueError(f'two records for {key}: {recs[key][0]} and {p}')
                recs[key] = (p, r)
            if grid is None:
                lon = (np.asarray(ds['lon'][:], float) + 180) % 360 - 180
                order = np.argsort(lon)
                zc = np.asarray(ds['depth'][:], float)
                zf = np.concatenate([[0.0], (zc[1:] + zc[:-1]) / 2, [zc[-1] + (zc[-1] - zc[-2]) / 2]])
                F0 = np.ma.filled(ds[temp][0], np.nan).astype(float)[:, :, order]
                grid = {'lon': lon[order], 'lat': np.asarray(ds['lat'][:], float), 'zc': zc, 'zf': zf,
                        'order': order, 'wet': np.isfinite(F0)}
    if grid is None:
        raise ValueError(f'no CF NetCDF files in {fields}')
    return grid, recs


def cell_of(grid, lon, lat):
    """(lat index, lon index) of each position's cell: the containing cell if it is wet at the surface, else the
    nearest wet one."""
    from scipy.spatial import cKDTree
    glon, glat = grid['lon'], grid['lat']
    lon = (np.asarray(lon, float) + 180) % 360 - 180
    edges = lambda c: np.concatenate([[c[0] - (c[1] - c[0]) / 2], (c[1:] + c[:-1]) / 2, [c[-1] + (c[-1] - c[-2]) / 2]])
    ix = np.clip(np.searchsorted(edges(glon), lon) - 1, 0, glon.size - 1)
    iy = np.clip(np.searchsorted(edges(glat), lat) - 1, 0, glat.size - 1)
    wet0 = grid['wet'][0]
    dry = ~wet0[iy, ix]
    if dry.any():
        wy, wx = np.nonzero(wet0)
        def xyz(lo, la):
            lo, la = np.radians(lo), np.radians(la)
            return np.c_[np.cos(la) * np.cos(lo), np.cos(la) * np.sin(lo), np.sin(la)]
        _, k = cKDTree(xyz(glon[wx], glat[wy])).query(xyz(lon[dry], np.asarray(lat, float)[dry]))
        iy, ix = iy.copy(), ix.copy()
        iy[dry], ix[dry] = wy[k], wx[k]
    return iy, ix, dry


def _estimate_file(args):
    path, out_dir, fields, temp, salt = args
    grid, recs = read_cf_grid(fields, temp)
    name = os.path.basename(path)[:-3]
    with netCDF4.Dataset(path) as ds:
        ds.set_auto_mask(False)
        depth = np.asarray(ds['prof_depth'][:], float)
        lon = np.asarray(ds['prof_lon'][:], float).ravel()
        lat = np.asarray(ds['prof_lat'][:], float).ravel()
        ym = (np.asarray(ds['prof_YYYYMMDD'][:], float) // 100).astype(int)
        has = {V: f'prof_{V}' in ds.variables for V in ('T', 'S')}
    iy, ix, moved = cell_of(grid, lon, lat)
    k0, k1, a, rule = vertical_weights(grid['zc'], grid['zf'], depth)
    upper_ok = (rule == 1) & (depth < grid['zf'][k1])
    est = {V: np.full((len(lon), len(depth)), FILL) for V in has if has[V]}
    missing_month = 0
    for m in np.unique(ym):
        sel = np.nonzero(ym == m)[0]
        rec = recs.get(int(m))
        if rec is None:
            missing_month += len(sel)
            continue
        with netCDF4.Dataset(rec[0]) as ds:
            for V, var in (('T', temp), ('S', salt)):
                if V not in est:
                    continue
                F = np.ma.filled(ds[var][rec[1]], np.nan).astype(float)[:, :, grid['order']]
                col = F[:, iy[sel], ix[sel]]                  # (nz, n profiles)
                f0, f1 = col[k0].T, col[k1].T
                v = np.full(f0.shape, np.nan)
                t = rule == 0
                v[:, t] = f0[:, t]
                b = rule == 1
                v[:, b] = np.where(np.isfinite(f1[:, b]), (1 - a[b]) * f0[:, b] + a[b] * f1[:, b],
                                   np.where(upper_ok[b], f0[:, b], np.nan))
                est[V][sel] = np.where(np.isfinite(v), v, FILL)
    dst = os.path.join(out_dir, name + '_model.nc'); tmp = dst + '.part'
    with netCDF4.Dataset(path) as src, netCDF4.Dataset(tmp, 'w') as o:
        o.createDimension('iPROF', len(lon)); o.createDimension('iDEPTH', len(depth))
        for v in ('prof_depth', 'prof_YYYYMMDD', 'prof_HHMMSS', 'prof_lon', 'prof_lat', 'prof_descr', 'prof_bin_id_a'):
            if v in src.variables:
                sv = src[v]
                for d in sv.dimensions:
                    if d not in o.dimensions:
                        o.createDimension(d, len(src.dimensions[d]))
                o.createVariable(v, sv.dtype, sv.dimensions, zlib=True)[:] = sv[:]
        for V, arr in est.items():
            ov = o.createVariable(f'prof_{V}estim', 'f8', ('iPROF', 'iDEPTH'), fill_value=FILL, zlib=True, complevel=4)
            ov[:] = arr
            ov.long_name = f'model {"temperature" if V == "T" else "salinity"} at the profile (monthly mean; see global attributes)'
        o.setncattr('model_equivalents', 'APPROXIMATE: sampled from monthly-mean CF fields on a regular lon/lat '
                    'grid, not a model run on these profiles (ecco_insitu.model_comparison.cf_estim)')
        o.setncattr('fields', os.path.abspath(fields)); o.setncattr('source_file', os.path.abspath(path))
        o.setncattr('horizontal', 'the grid cell containing prof_lon/lat; the nearest wet cell if that one is land')
        o.setncattr('vertical', 'as MITgcm profiles_interp.F (linear between level centers; land has no value)')
        o.setncattr('time', "the record in the profile's calendar month")
    os.replace(tmp, dst)
    n = {V: int((arr != FILL).sum()) for V, arr in est.items()}
    return (f'{name}: {len(lon):,} profiles; model values T {n.get("T", 0):,}, S {n.get("S", 0):,}; '
            f'profiles in months with no field: {missing_month:,}; moved to the nearest wet cell: {int(moved.sum()):,}')


def run(data_dir, out_dir, fields, temp='thetao', salt='so', n_workers=4):
    """Write ``<out_dir>/<name>_model.nc`` for every ``*.nc`` in ``data_dir`` (searched recursively); returns the
    summary lines."""
    os.makedirs(out_dir, exist_ok=True)
    files = sorted(glob.glob(os.path.join(data_dir, '**', '*.nc'), recursive=True))
    with ProcessPoolExecutor(n_workers) as ex:
        out = []
        for line in ex.map(_estimate_file, [(f, out_dir, fields, temp, salt) for f in files]):
            print(line, flush=True); out.append(line)
    return out


def cli(argv=None):
    """Command-line entry point (``ecco-insitu cf-estim``); see the module description."""
    ap = argparse.ArgumentParser(description=__doc__.split('\n\n')[1],
                                 formatter_class=argparse.RawDescriptionHelpFormatter, epilog=__doc__)
    ap.add_argument('--fields', required=True, help='a CF NetCDF file, or a folder of them, with monthly records')
    ap.add_argument('--data', required=True, help='folder of profile files (searched recursively)')
    ap.add_argument('--out', required=True, help='output folder for <name>_model.nc')
    ap.add_argument('--temp', default='thetao', help='temperature variable (default thetao)')
    ap.add_argument('--salt', default='so', help='salinity variable (default so)')
    ap.add_argument('-n', type=int, default=4, help='parallel workers (default 4)')
    a = ap.parse_args(argv)
    run(a.data, a.out, a.fields, a.temp, a.salt, a.n)
    return 0


if __name__ == '__main__':
    sys.exit(cli())
