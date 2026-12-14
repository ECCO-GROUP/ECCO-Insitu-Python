"""
The assistant's compact data: the parts of a profile-analyze folder that the tools (:mod:`tools`) read, in a form
the public site's assistant (AWS Lambda) can load without netCDF4, pandas or cartopy.

- ``meta.json``: classes, cost types, depth levels, years, bin centers, each bin's area name, and the report's and
  guide's own text (for explain);
- ``<class>__<cost type>.npz``: the per-level and per-month series the tools use, the per-(bin, level) arrays
  (mean term, offsets and their counts), and the explorer's sparse sums summed over years to (bin, level)
  (``binlev__<V>__<unsplit|split_own>__sum`` / ``__n``), all float32 except counts and months.

The tools give the same numbers on the bundle as on the folder (checked by tests/unit/test_assistant.py on a small
analysis, and on the full one when the bundle is written: ``check=True``). Written by ``publish-reports`` next to the
explorer data, so the assistant always matches the published site; by hand:
``python -m ecco_insitu.diagnostics.assistant.bundle <analysis folder> <out folder>``.
"""
import argparse
import io
import json
import re
from pathlib import Path

import numpy as np

from ecco_insitu.diagnostics.assistant import tools as T

# the saved variables the tools read (besides the explorer's sums, which are reduced to binlev__*)
KEEP = re.compile(r'^(yyyymm|a02_[TS]_count_depth|tdc_[TS]_(count|yyyymm)'
                  r'|a03__a__[TS]__(unsplit|split_own)__true__(mean|count)_depth'
                  r'|a07__a__[TS]__(unsplit|split_own)__true__(mean_per_datum|count)_time'
                  r'|meanterm__[TS]__true__(by_bin_depth|mean_depth|nbins_depth)'
                  r'|bias_own_(count_)?[TS])$')


def _small(x):
    x = np.asarray(x)
    return x.astype(np.float32) if x.dtype.kind == 'f' else x


def write(analysis_dir, out, bin_csv=None, check=True):
    """Write the bundle of ``analysis_dir`` to the folder ``out``; returns its size in bytes."""
    A = T.Analysis(analysis_dir, bin_csv)
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    variables = {}
    for src in A.sources:
        for ct in A.cost_types:
            try:
                names = A.names(src, ct)
            except T.ToolError:
                continue
            arrs = {n: _small(A._get(src, ct, n)) for n in names if KEEP.match(n)}
            for V in T.VARS:
                for core in ('unsplit', 'split_own'):
                    try:
                        s, n = A.binlev(src, ct, V, core)
                    except T.ToolError:
                        continue
                    arrs[f'binlev__{V}__{core}__sum'] = s.astype(np.float32)
                    arrs[f'binlev__{V}__{core}__n'] = n.astype(np.int32)
            buf = io.BytesIO()
            np.savez_compressed(buf, **arrs)
            (out / f'{src}__{ct}.npz').write_bytes(buf.getvalue())
            variables[f'{src}|{ct}'] = sorted(arrs)
    meta = {'sources': A.sources, 'cost_types': A.cost_types, 'depth': [float(z) for z in A.depth],
            'years': list(A.years), 'bin_ll': None if A.bin_ll is None else np.round(A.bin_ll, 5).tolist(),
            'area_names': list(A.area_names) if A.bin_ll is not None else [], 'texts': A.texts,
            'variables': variables, 'analysis': str(Path(analysis_dir).resolve().name)}
    (out / 'meta.json').write_text(json.dumps(meta))
    if check:
        _check(A, Bundle(out))
    return sum(f.stat().st_size for f in out.iterdir())


def Bundle(folder):
    """The bundle in ``folder``, as the tools read it."""
    folder = Path(folder)
    return T.Bundle(lambda name: (folder / name).read_bytes())


# the calls compared between the folder and its bundle; the summed (bin, level) sums are float32 in the bundle, so
# a rounded number may differ in its last digit: compared to 3 significant digits, as the tools round
CHECK_CALLS = [('list_contents', {}), ('explain', {'topic': '05'}), ('explain', {'topic': 'terms'})] + [
    (name, dict(args, src=src, cost_type=ct)) for name, args in (
        ('cost_vs_depth', {'part': 'mean'}), ('cost_vs_time', {'part': 'anomaly'}),
        ('where_high', {'part': 'unsplit', 'depth_from': 0, 'depth_to': 2000}),
        ('offset_vs_variability', {}), ('region_cost', {'region': 'Labrador Sea', 'part': 'mean'}))
    for src, ct in (('PFL', 'vs_V4r6'), ('CTD_WOD', 'vs_clim'))]


def _close(a, b):
    if isinstance(a, dict) and isinstance(b, dict):
        return a.keys() == b.keys() and all(_close(a[k], b[k]) for k in a)
    if isinstance(a, list) and isinstance(b, list):
        return len(a) == len(b) and all(_close(x, y) for x, y in zip(a, b))
    if isinstance(a, float) and isinstance(b, float):
        return abs(a - b) <= 1e-2 * max(abs(a), abs(b), 1e-12)
    return a == b


def _check(A, B):
    """The tools give the same results on the folder and on the bundle (ValueError otherwise)."""
    for name, args in CHECK_CALLS:
        if 'src' in args and (args['src'] not in A.sources or args['cost_type'] not in A.cost_types):
            continue
        a, b = T.call(A, name, args), T.call(B, name, args)
        if not _close(json.loads(json.dumps(a, default=str)), json.loads(json.dumps(b, default=str))):
            raise ValueError(f'the bundle differs from the analysis on {name} {args}:\n{a}\n{b}')


def cli(argv=None):
    """Command line: write the bundle of an analysis folder."""
    from ecco_insitu import config as config_loader
    p = argparse.ArgumentParser(description='Write the assistant\'s compact data for an analysis folder.')
    p.add_argument('analysis_dir')
    p.add_argument('out')
    a = p.parse_args(argv)
    csv = config_loader.get(config_loader.load([], []), 'paths.geodesic_bin_csv')
    size = write(a.analysis_dir, a.out, csv)
    print(f'{a.out}: {size / 1e6:.0f} MB')


if __name__ == '__main__':
    cli()
