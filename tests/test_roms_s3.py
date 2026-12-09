from datetime import datetime
from types import SimpleNamespace

import netCDF4
import numpy as np
import pytest
from pyproj import Proj

from fvtools.grid import roms_grid
from fvtools.grid.roms import s3_source
from fvtools.interpolators.roms_interpolators import N4ROMS
from fvtools.setup.initial.roms import Roms2FVCOMRestart
from fvtools.setup.nesting.roms import make_fileList


TIME_UNITS = 'hours since 2024-12-31 00:00:00'
FVCOM_UNITS = 'days since 1858-11-17 00:00:00'


def write_history(path, hours, clock='ocean_time', *, omit_coordinates=(),
                  stretching=4, stretching_name='Vstretching', stretching_as_attribute=False):
    # Use the same native staggered layout as the local HI readers, including
    # one missing wet-field value to compare xarray and netCDF4 masks.
    with netCDF4.Dataset(path, 'w') as nc:
        dims = {
            clock: len(hours), 's_rho': 2, 's_w': 3,
            'eta_rho': 3, 'xi_rho': 4, 'eta_u': 3, 'xi_u': 3,
            'eta_v': 2, 'xi_v': 4,
        }
        for name, size in dims.items():
            nc.createDimension(name, size)

        time = nc.createVariable(clock, 'f8', (clock,))
        time.units = TIME_UNITS
        time[:] = hours
        for coord in ('rho', 'u', 'v'):
            grid = (f'eta_{coord}', f'xi_{coord}')
            shape = tuple(dims[axis] for axis in grid)
            eta, xi = np.indices(shape)
            nc.createVariable(f'lon_{coord}', 'f8', grid)[:] = 13 + xi / 100
            nc.createVariable(f'lat_{coord}', 'f8', grid)[:] = 68 + eta / 100
            nc.createVariable(f'mask_{coord}', 'i1', grid)[:] = 1
            if coord == 'rho':
                nc.createVariable('h', 'f8', grid)[:] = 30
                nc.createVariable('angle', 'f8', grid)[:] = 0
                fields = ('salt', 'temp', 'zeta')
            else:
                fields = (coord, f'{coord}bar')
            for field in fields:
                axes = (clock, *grid) if field in ('zeta', 'ubar', 'vbar') else (clock, 's_rho', *grid)
                field_shape = tuple(dims[axis] for axis in axes)
                nc.createVariable(field, 'f4', axes, zlib=True, fill_value=-999.)[:] = (
                    np.arange(np.prod(field_shape)).reshape(field_shape))
        nc['salt'][0, 1, 1, 1] = -999.
        nc.createVariable('hc', 'f8').assignValue(5.)
        if stretching_as_attribute:
            nc.setncattr(stretching_name, stretching)
        elif stretching_name is not None:
            nc.createVariable(stretching_name, 'i4').assignValue(stretching)
        for axis, curve, values in (
            ('s_rho', 'Cs_r', [-0.75, -0.25]), ('s_w', 'Cs_w', [-1., -0.5, 0.]),
        ):
            if axis not in omit_coordinates:
                nc.createVariable(axis, 'f8', (axis,))[:] = values
            nc.createVariable(curve, 'f8', (axis,))[:] = values


class FakeArchive:
    def __init__(self, paths):
        self.paths = paths
        self.handles = []
        self.listings = []

    def ls(self, prefix, *, detail):
        self.listings.append(prefix)
        entries = [{'name': key.removeprefix('s3://'), 'type': 'file'}
                   for key in self.paths if key.startswith(f'{prefix}/')]
        if not entries:
            raise FileNotFoundError(prefix)
        return entries

    def open(self, path, mode, **kwargs):
        handle = self.paths[path].open(mode)
        self.handles.append((path, handle))
        return handle


def test_s3_filelist_uses_actual_records_across_year_and_preserves_indices(tmp_path, monkeypatch):
    source = roms_grid.get_roms_grid('IMR-NK-S3')
    prefix = source.s3_prefix
    previous = f'{prefix}/2024/norkyst_800m_his.nc4_2024123101-2025010101'
    current = f'{prefix}/2025/norkyst_800m_his_2025010101-2025010200.nc4'
    unrelated = f'{prefix}/2025/README.txt'
    paths = {url: tmp_path / f'{i}.nc' for i, url in enumerate([previous, current, unrelated])}
    write_history(paths[previous], [1, 24, 25])
    write_history(paths[current], [25, 26, 48], clock='time',
                  omit_coordinates=('s_w',), stretching_name='Vstretch')
    archive = FakeArchive(paths)
    monkeypatch.setattr(s3_source, '_filesystem', lambda: archive)

    dates, files, indices = make_fileList('2025-01-01', '2025-01-01', source)
    np.testing.assert_array_equal(
        dates, netCDF4.date2num([datetime(2025, 1, 1, hour) for hour in range(3)], FVCOM_UNITS))
    assert files == [previous, current, current]
    assert indices == [1, 0, 1]
    assert source.test_day(datetime(2025, 1, 1)) == current
    assert archive.listings == [f'{prefix}/2024', f'{prefix}/2025']
    assert all(handle.closed for _, handle in archive.handles)
    with pytest.raises(roms_grid.NoAvailableData, match='2025-01-03'):
        make_fileList('2025-01-01', '2025-01-03', source)
    source.load_grid_from_nc(current)
    np.testing.assert_allclose(source.s_w, [-1, -.5, 0])
    assert archive.handles[-1][1].closed


@pytest.mark.parametrize('omit_w', [False, True])
def test_norfjords_s3_matches_local_hi_grid_and_staggered_slices(tmp_path, monkeypatch, omit_w):
    prefix = 's3://osea-roms/Norfjords/A01_v3/his'
    local = tmp_path / 'history.nc'
    remote = f'{prefix}/2026/norfjords_160m_his.nc4_2026092601-2026092700'
    restart_time = datetime(2026, 9, 26, 1)
    first_hour = netCDF4.date2num(restart_time, TIME_UNITS)
    write_history(local, [first_hour, first_hour + 1],
                  omit_coordinates=('s_w',) if omit_w else (),
                  stretching=5, stretching_as_attribute=omit_w)
    archive = FakeArchive({remote: local})
    monkeypatch.setattr(s3_source, '_filesystem', lambda: archive)

    grid = roms_grid.get_roms_grid('IMR-NF-S3', Proj('epsg:32633'), configuration='A01_v3')
    grid.load_grid(date=restart_time)
    baseline = roms_grid.get_roms_grid('IMR-NF')
    baseline.load_grid_from_nc(local)
    for field in ('h_rho', 'lon_rho', 'lon_u', 'lon_v', 'u_mask', 'v_mask', 'rho_mask', 's_rho', 's_w'):
        np.testing.assert_array_equal(getattr(grid, field), getattr(baseline, field))
    np.testing.assert_array_equal(grid.s_rho, [-.75, -.25])
    np.testing.assert_allclose(grid.s_w, [-1, -.01 if omit_w else -.5, 0])
    # Interface depths combine the reconstructed s_w and the stored Cs_w.
    np.testing.assert_allclose(grid.zw_rho[:, 0, 0], [-30, -12.9 if omit_w else -15, 0])
    assert roms_grid.get_roms_grid(grid) is grid

    reader = roms_grid.RomsDownloader()
    reader.N4 = SimpleNamespace(
        m_ri=1, x_ri=2, m_rj=1, x_rj=3,
        m_ui=1, x_ui=2, m_uj=0, x_uj=1,
        m_vi=0, x_vi=0, m_vj=1, x_vj=3)
    with reader.reuse_roms_datasets():
        first = reader.read_timestep(0, remote, sigma=-1)
        second = reader.read_timestep(1, remote, sigma=-1)
        assert not archive.handles[-1][1].closed
    # A date probe, a grid read and one handle shared across both timesteps.
    assert len(archive.handles) == 3
    assert all(handle.closed for _, handle in archive.handles)
    for i, actual in enumerate((first, second)):
        expected = reader.read_timestep(i, local, sigma=-1)
        for field in ('salt', 'temp', 'zeta', 'u', 'v', 'ua', 'va'):
            a, b = getattr(actual, field), getattr(expected, field)
            np.testing.assert_array_equal(np.ma.getmaskarray(a), np.ma.getmaskarray(b))
            np.testing.assert_array_equal(a.compressed(), b.compressed())

    restart = tmp_path / 'restart.nc'
    with netCDF4.Dataset(restart, 'w') as nc:
        nc.createDimension('time', 1)
        nc.createVariable('time', 'f8', ('time',))[:] = netCDF4.date2num(restart_time, FVCOM_UNITS)
    reader = Roms2FVCOMRestart.__new__(Roms2FVCOMRestart)
    reader.restartfile, reader.restart_time, reader.ROMS = restart, restart_time, grid
    reader.find_roms_to_start_from(verbose=True)
    assert reader.path == remote
    np.testing.assert_array_equal(reader.z, np.arange(12).reshape(3, 4))

    # A normal uv=False restart only hands rho-point metadata to its downloader.
    n4 = N4ROMS()
    n4.uv = False
    n4.ROMS = SimpleNamespace(fv_rho_mask=np.ones((3, 4), dtype=bool))
    n4.FV = SimpleNamespace(cell_utm_angle=None)
    n4.rho_index = n4.rho_coef = None
    reader.N4 = n4.dump()
    data = reader.download(variables=['salt', 'temp', 'zeta'])
    assert data.temp.shape == (12, 2)


def test_norfjords_configuration_restricts_the_listing(monkeypatch):
    root = 's3://osea-roms/Norfjords'
    name = 'norfjords_160m_his.nc4_2026092601-2026092700'
    first = f'{root}/A01_v2/his/2026/{name}'
    second = f'{root}/A01_v3/his/2026/{name}'
    archive = FakeArchive({first: None, second: None})
    monkeypatch.setattr(s3_source, '_filesystem', lambda: archive)
    selected = roms_grid.IMRNorFjordsS3('A01_v3/')
    start, stop = datetime(2026, 9, 26), datetime(2026, 9, 27)
    assert selected.files_between(start, stop) == [second]
    assert archive.listings == [f'{root}/A01_v3/his/2026']
    with pytest.raises(roms_grid.InputError, match='Choose a NorFjords configuration'):
        roms_grid.get_roms_grid('IMR-NF-S3')
    with pytest.raises(roms_grid.InputError, match='Choose a NorFjords configuration'):
        roms_grid.IMRNorFjordsS3('A01_v3/his')


@pytest.mark.parametrize('mother', ['IMR-NF', 'IMR-NKv3'])
def test_local_hi_loads_history_from_root_and_subdirectories(tmp_path, mother):
    first = tmp_path / 'history.nc4_2024123101-2025010100'
    (tmp_path / '2025').mkdir()
    second = tmp_path / '2025' / 'history_2025010101-2025010200.nc'
    for path, start in ((first, 1), (second, 25)):
        write_history(path, np.arange(start, start + 24), clock='time',
                      omit_coordinates=('s_rho', 's_w'), stretching_name='Vstretch')

    grid = roms_grid.get_roms_grid(mother, Proj('epsg:32633'))
    grid.local_folder = str(tmp_path) + '/'
    assert grid.test_day(datetime(2024, 12, 31)) == str(first)
    assert grid.test_day(datetime(2025, 1, 1)) == str(second)
    grid.load_grid(date=datetime(2025, 1, 1))
    np.testing.assert_allclose(grid.s_rho, [-.75, -.25])
    np.testing.assert_allclose(grid.s_w, [-1, -.5, 0])


@pytest.mark.parametrize('mother', ['IMR-NK-S3', 'IMR-NF-S3'])
def test_hi_s3_factory_accepts_an_explicit_archive_prefix(monkeypatch, mother):
    prefix = 's3://test-bucket/history'
    path = f'{prefix}/2025/hi_grid_2025010101-2025010200.nc'
    archive = FakeArchive({path: None})
    monkeypatch.setattr(s3_source, '_filesystem', lambda: archive)
    grid = roms_grid.get_roms_grid(mother, s3_prefix=prefix)
    assert grid.files_between(datetime(2025, 1, 1, 1), datetime(2025, 1, 2)) == [path]


def test_norfjords_s3_selects_one_series_in_a_shared_flat_archive(monkeypatch):
    prefix = 's3://test-bucket/NorFjords/his'
    first = f'{prefix}/fjord_a_his.nc4_2025010101-2025010200'
    second = f'{prefix}/fjord_b_his_2025010101-2025010200.nc4'
    archive = FakeArchive({first: None, second: None})
    monkeypatch.setattr(s3_source, '_filesystem', lambda: archive)
    start, stop = datetime(2025, 1, 1), datetime(2025, 1, 2)
    ambiguous = roms_grid.IMRNorFjordsS3(prefix, year_folders=False)
    with pytest.raises(roms_grid.InputError, match='Multiple ROMS series'):
        ambiguous.files_between(start, stop)
    selected = roms_grid.IMRNorFjordsS3(
        s3_prefix=prefix, filename_prefix='fjord_b_his', year_folders=False)
    assert selected.files_between(start, stop) == [second]
    assert archive.listings == [prefix, prefix]


@pytest.mark.parametrize('use_s3', [False, True])
def test_hi_grid_missing_s_w_requires_stretching_metadata(tmp_path, monkeypatch, use_s3):
    local = tmp_path / 'history.nc'
    write_history(local, [1], omit_coordinates=('s_w',), stretching_name=None)
    if use_s3:
        path = 's3://test-bucket/history.nc'
        archive = FakeArchive({path: local})
        monkeypatch.setattr(s3_source, '_filesystem', lambda: archive)
        grid = roms_grid.get_roms_grid('IMR-NK-S3')
    else:
        path, grid = local, roms_grid.get_roms_grid('IMR-NF')
    with pytest.raises(ValueError, match='Vstretching/Vstretch metadata is absent'):
        grid.load_grid_from_nc(path)
