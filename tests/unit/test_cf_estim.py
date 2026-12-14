"""ecco-insitu cf-estim on a tiny synthetic CF grid: the containing cell, the nearest wet cell for a profile on
land, linear depth interpolation, the month, and no value below the deepest level or in a month with no field."""
import netCDF4
import numpy as np

from ecco_insitu.model_comparison import cf_estim
from ecco_insitu.model_comparison.monthly_estim import FILL


def _fields(path):
    """A 4 x 3 degree grid, 3 levels (10, 30, 50 m), two months (2016-01, 2016-02). T = month + depth/10 + lon/100,
    S = 35; the cell at lon 1.5, lat 0.5 is land."""
    lon, lat, zc = np.array([0.5, 1.5, 2.5, 3.5]), np.array([-0.5, 0.5, 1.5]), np.array([10.0, 30.0, 50.0])
    with netCDF4.Dataset(path, 'w') as o:
        for d, n in (('time', 2), ('depth', 3), ('lat', 3), ('lon', 4)):
            o.createDimension(d, n)
        t = o.createVariable('time', 'f8', ('time',)); t.units = 'days since 2016-01-01'; t[:] = [15, 45]
        o.createVariable('depth', 'f8', ('depth',))[:] = zc
        o.createVariable('lat', 'f8', ('lat',))[:] = lat
        o.createVariable('lon', 'f8', ('lon',))[:] = lon
        T = np.empty((2, 3, 3, 4)); S = np.full((2, 3, 3, 4), 35.0)
        for m in range(2):
            T[m] = (m + 1) + zc[:, None, None] / 10 + lon[None, None, :] / 100
        T[:, :, 1, 1] = np.nan; S[:, :, 1, 1] = np.nan
        o.createVariable('thetao', 'f4', ('time', 'depth', 'lat', 'lon'), fill_value=np.float32(1e20))[:] = np.ma.masked_invalid(T)
        o.createVariable('so', 'f4', ('time', 'depth', 'lat', 'lon'), fill_value=np.float32(1e20))[:] = np.ma.masked_invalid(S)


def _profiles(path):
    """Three profiles: in a wet cell (lon 2.4, Jan), on the land cell (lon 1.4, lat 0.6, Feb), and in March
    (no field); depths 20 m (between levels), 55 m (within half a level below the deepest), 80 m (too deep)."""
    with netCDF4.Dataset(path, 'w') as o:
        o.createDimension('iPROF', 3); o.createDimension('iDEPTH', 3)
        o.createVariable('prof_depth', 'f8', ('iDEPTH',))[:] = [20.0, 55.0, 80.0]
        o.createVariable('prof_lon', 'f8', ('iPROF',))[:] = [2.4, 1.4, 2.4]
        o.createVariable('prof_lat', 'f8', ('iPROF',))[:] = [0.4, 0.6, 0.4]
        o.createVariable('prof_YYYYMMDD', 'f8', ('iPROF',))[:] = [20160110, 20160220, 20160310]
        o.createVariable('prof_HHMMSS', 'f8', ('iPROF',))[:] = [0, 0, 0]
        o.createVariable('prof_T', 'f8', ('iPROF', 'iDEPTH'))[:] = 0.0
        o.createVariable('prof_S', 'f8', ('iPROF', 'iDEPTH'))[:] = 0.0


def test_cf_estim_on_a_tiny_grid(tmp_path):
    _fields(tmp_path / 'fields.nc')
    (tmp_path / 'data').mkdir()
    _profiles(tmp_path / 'data' / 'P.nc')
    lines = cf_estim.run(str(tmp_path / 'data'), str(tmp_path / 'out'), str(tmp_path / 'fields.nc'), n_workers=1)
    assert 'moved to the nearest wet cell: 1' in lines[0]
    with netCDF4.Dataset(tmp_path / 'out' / 'P_model.nc') as ds:
        ds.set_auto_mask(False)
        T, S = ds['prof_Testim'][:], ds['prof_Sestim'][:]
    # profile 0: cell lon 2.5, Jan: 20 m halfway between 10 and 30 m -> 1 + 2 + 0.025; 55 m -> the 50 m value
    assert np.allclose(T[0, :2], [1 + 2.0 + 0.025, 1 + 5.0 + 0.025], atol=1e-5)
    assert T[0, 2] == FILL                                   # 80 m: below the deepest level by more than half
    # profile 1 (lon 1.4, lat 0.6) is in the land cell (1.5, 0.5); the nearest wet cell center is (0.5, 0.5); Feb
    assert np.allclose(T[1, :2], [2 + 2.0 + 0.005, 2 + 5.0 + 0.005], atol=1e-5)
    assert np.all(T[2] == FILL) and np.all(S[2] == FILL)    # March: no field
    assert np.allclose(S[:2, :2], 35.0)
