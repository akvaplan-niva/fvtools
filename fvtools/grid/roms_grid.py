# ==================================================================================================================
#                                Routines to access specific ROMS models
# =================================================================================================================
from contextlib import contextmanager
import numpy as np
import time as time_mod
import os
import re
import netCDF4
import xarray as xr

from datetime import datetime, timedelta
from functools import cached_property
from netCDF4 import Dataset
from dataclasses import dataclass, field
from .roms.cropper_roms import ROMSCropper
from .roms.source_adapter import NATIVE_ROMS, NORKYST_V3_HINDCAST
from .roms.coastal_mask import probe_hindcast_wet_crop
from .roms.s3_source import S3Dataset, history_objects

from fvtools.util.thredds_io import is_retryable_netcdf_error
from fvtools.util.thredds_io import SourcePool
from fvtools.util.thredds_io import source_dataset
from fvtools.util.thredds_io import retry_read


def open_roms_dataset(path, mode=None, *, opener=None):
    """Open native NetCDF/OPeNDAP paths or HI S3 objects for reading."""
    if isinstance(path, str) and path.startswith('s3://'):
        return S3Dataset(path)
    if opener is None:
        opener = Dataset
    return opener(path) if mode is None else opener(path, mode)


def read_roms_values(variable, key):
    """Materialize only the requested slice, with common missing-value semantics."""
    selected = variable[key]
    if isinstance(selected, xr.DataArray):
        # Interpolation consumes NumPy arrays with positional axes and masks.
        return selected.to_masked_array(copy=False)
    return selected


def read_roms_datetimes(nc, key=slice(None)):
    clock = get_roms_time_variable(nc)
    values = read_roms_values(clock, key)
    if np.ma.getmaskarray(values).any() or not np.isfinite(values).all():
        raise ValueError('ROMS time axis contains missing or non-finite records')
    return netCDF4.num2date(values, units=clock.units,
                           calendar=getattr(clock, 'calendar', 'standard'),
                           only_use_cftime_datetimes=False)


def get_roms_time_variable(nc):
    """Get the time axis of operational or hindcast ROMS NetCDF files.

    Prefer ``ocean_time`` when both names are present, as in the original
    operational products. Hindcast files may use ``time`` instead.
    This only selects a NetCDF variable; it performs no remote data read.
    """
    for name in ('ocean_time', 'time'):
        if name in nc.variables:
            return nc.variables[name]
    raise ValueError("ROMS source has neither 'ocean_time' nor 'time'")


def compute_roms_s_coordinates(nlevels, vstretching):
    """Return the ROMS rho and w coordinates in bottom-to-surface order."""
    n = int(nlevels)
    if n < 1 or n != nlevels:
        raise ValueError(f'Invalid number of ROMS s_rho levels: {nlevels!r}')

    metadata = np.ma.asarray(vstretching)
    if metadata.size != 1 or np.ma.is_masked(metadata):
        raise ValueError('ROMS Vstretching must be a single integer')
    version = float(metadata.item())
    k_rho = np.arange(n, dtype=np.float64) + 0.5
    k_w = np.arange(n + 1, dtype=np.float64)
    if version in (1, 2, 3, 4):
        return (k_rho - n) / n, (k_w - n) / n
    if version != 5:
        raise ValueError(f'Unsupported ROMS Vstretching={version:g}; expected 1-5')
    if n < 2:
        raise ValueError('Vstretching=5 requires at least two ROMS layers')

    # The quadratic Souza coordinates are defined in ROMS/Utility/set_scoord.F.
    def souza_s(k):
        return (-(k*k - 2.0*k*n + k + n*n - n) / (n*n - n)
                - 0.01*(k*k - k*n) / (1.0 - n))

    s_w = souza_s(k_w)
    s_w[0], s_w[-1] = -1.0, 0.0
    return souza_s(k_rho), s_w


def get_roms_vstretch(nc):
    """Read the stretching version from a scalar variable or global attribute."""
    for name in ('Vstretch', 'Vstretching'):
        if name in nc.variables:
            return read_roms_values(nc.variables[name], Ellipsis)
    for name in ('Vstretching', 'Vstretch'):
        value = nc.attrs.get(name) if isinstance(nc, S3Dataset) else getattr(nc, name, None)
        if value is not None:
            return value
    return None


def read_roms_s_coordinates(nc, *, vstretching=None):
    """Use stored coordinates and reconstruct missing ones using the ROMS version."""
    variables = nc.variables
    nlevels = len(variables['Cs_r'])
    if len(variables['Cs_w']) != nlevels + 1:
        raise ValueError('ROMS Cs_w must contain N+1 interfaces')

    # Xarray can synthesize an index for a dimension without a coordinate.
    # Check membership to distinguish such a dimension from a stored variable.
    coordinates = {
        name: read_roms_values(variables[name], slice(None))
        for name in ('s_rho', 's_w') if name in variables
    }
    if len(coordinates) < 2:
        if vstretching is None:
            vstretching = get_roms_vstretch(nc)
        if vstretching is None:
            raise ValueError('Cannot calculate missing ROMS s-coordinates: '
                             'Vstretching/Vstretch metadata is absent')
        s_rho, s_w = compute_roms_s_coordinates(nlevels, vstretching)
        coordinates.setdefault('s_rho', s_rho)
        coordinates.setdefault('s_w', s_w)

    for name, length in (('s_rho', nlevels), ('s_w', nlevels + 1)):
        if coordinates[name].shape != (length,):
            raise ValueError(f'ROMS {name} must have shape ({length},)')
    return coordinates['s_rho'], coordinates['s_w']


def get_roms_grid(mother, projection=None, *, configuration=None, s3_prefix=None):
    '''
    Returns a ROMS object for the mother model of question
    - we currently have readers for NorShelf (mother=NS) and the MET NorKyst models (NKv2 and NKv3).

    NorKyst is a 800 m grid spacing ROMS model intended for Norway-scale fjord studies. NorShelf is a data assimilated
    ROMS model often used for SAR operational forecasting and other outside-of-the-coast applications.

    Use 'IMR-NKv3' or 'IMR-NF' for local HI history. For S3, use 'IMR-NK-S3'
    or 'IMR-NF-S3' with a NorFjords configuration such as 'A01_v3'. An
    explicit s3_prefix selects a different archive folder. A configured
    ROMSbase instance can also be passed as mother.
    '''
    if configuration is not None and mother != 'IMR-NF-S3':
        raise InputError('configuration is only used with IMR-NF-S3')
    if s3_prefix is not None and mother not in ('IMR-NK-S3', 'IMR-NKv3-S3', 'IMR-NF-S3'):
        raise InputError('s3_prefix is only used with an HI S3 reader')

    if isinstance(mother, ROMSbase):
        ROMS = mother

    elif mother == 'D-NS':
        ROMS = NorShelf(avg = True)

    elif mother == 'H-NS':
        ROMS = NorShelf(avg = False)

    elif mother == 'NKv2':
        ROMS = METNorKystV2()
    
    elif mother == 'NKv3':
        ROMS = METNorKystV3()

    elif mother in ('NKv3-hindcast', 'NKv3H'):
        ROMS = METNorKystV3Hindcast()

    elif mother == 'IMR-NF':
        ROMS = IMRNorFjords()

    elif mother == 'IMR-NKv3':
        ROMS = IMRNorKystv3()

    elif mother in ('IMR-NK-S3', 'IMR-NKv3-S3'):
        ROMS = IMRNorKystS3(s3_prefix)

    elif mother == 'IMR-NF-S3':
        ROMS = IMRNorFjordsS3(configuration, s3_prefix=s3_prefix)

    else:
        raise InputError(f'{mother=} is not a valid option. See docstring for more info.')

    if projection is not None:
        ROMS.Proj = projection

    return ROMS

# Classes that lets us access ROMS data from thredds server, grid information and routines to crop a ROMS domain to cover an FVCOM domain
# ----
class ROMSdepths:
    @property
    def zeta(self):
        '''
        z is the sea surface elevation interpolated from ROMS. Its added to h_rho later, and will be used
        when computing the vertical interpolation coefficients
        '''
        if not hasattr(self, '_zeta'):
            self._zeta = np.zeros(self.lon_rho.shape)
        return self._zeta

    @zeta.setter
    def zeta(self, var):
        '''SSE at rho points'''
        if var.shape != self.lon_rho.shape:
            raise ValueError(f'zeta and h_rho needs to have the same shape')
        self._zeta = var
    
    @property
    def h_rho(self):
        '''depth at rho points'''
        return self._h_rho + self.zeta
    
    @h_rho.setter
    def h_rho(self, var):
        self._h_rho = var

    @property
    def h_u(self):
        return (self.h_rho[:, 1:]   + self.h_rho[:, :-1])/2
    
    @property
    def h_v(self):
        return (self.h_rho[1:, :]   + self.h_rho[:-1, :])/2

    @property
    def S_rho(self):
        '''
        Depth where scalar-variables are stored
        - Will depend on which stretching function the ROMS model was operated with
        - See more details in the ROMS documentation, 
        '''
        S_rho = np.tile(np.zeros((self.lon_rho.shape))[:,:, None], (1,1,len(self.Cs_r)))
        for i, (s, c) in enumerate(zip(self.s_rho, self.Cs_r)):
            S_rho[:, :, i] = (self.hc*s + self.h_rho[:, :]*c)/(self.hc+self.h_rho)
        return S_rho

    @property
    def S_w(self):
        '''
        Depth at interface between sigma layers (as well as top/bottom). Stored in the same way as internally in ROMS
        '''
        S_w   = np.tile(np.zeros((self.lon_rho.shape))[None, :, :], (len(self.Cs_w), 1, 1))
        for i, (s, c) in enumerate(zip(self.s_w, self.Cs_w)):
            S_w[i, :, :] = (self.hc*s + self.h_rho[:, :]*c)/(self.hc+self.h_rho)
        return S_w

    @property
    def zw_rho(self):
        '''depth at sigma-interfaces'''
        return self.h_rho[None, :, :] * self.S_w

    @property
    def z_rho(self):
        '''depth at centre of sigma layers'''
        return self.h_rho[:, :, None] * self.S_rho

    @property
    def z_u(self):
        return(self.z_rho[:, 1:, :] + self.z_rho[:, :-1, :])/2

    @property
    def zw_u(self):
        return (self.zw_rho[:, :, 1:] + self.zw_rho[:, :, :-1])/2

    @property
    def z_v(self):
        return (self.z_rho[1:, :, :] + self.z_rho[:-1, :, :])/2

    @property
    def zw_v(self):
        return (self.zw_rho[:, 1:, :] + self.zw_rho[:, :-1, :])/2

    @cached_property
    def dsigma_u(self):
        '''sigma layer thickness at u-points'''
        return np.diff(self.zw_u, axis = 0)/self.h_u[None, :, :]

    @cached_property
    def dsigma_v(self):
        return np.diff(self.zw_v, axis = 0)/self.h_v[None, :, :]

class ROMSbase(ROMSdepths, ROMSCropper):
    '''
    Containing methods we need when trying to couple a FVCOM and ROMS model
    '''
    source_adapter = NATIVE_ROMS

    @property
    def is_collocated(self):
        return self.source_adapter.collocated
    def load_grid(self, xbounds=None, ybounds=None, offset=7500, date = None):
        '''
        Load grid from ROMS output file
        - xbounds: limit of the domain in x-direction
        - ybounds: limit of the domain in the y-direction
        - offset:  offset in x-y direction (to make sure to include all relevant ROMS points)
        '''
        # Add xbounds and ybounds to self
        self.xbounds = xbounds
        self.ybounds = ybounds
        self.offset  = offset

        date = datetime.now() if date is None else date
        try:
            path = self.test_day(date)
        except Exception as exc:
            raise ValueError(f'Could not find a valid {self} file for {date}: {exc}') from exc

        # Load grid positions
        self.load_grid_from_nc(path)
        self.get_x_y_z()


    def load_grid_from_nc(self, path):
        '''
        Load the position data we need to get going
        - positions (of rho, u and v points)
        - depth (at rho points)
        - stretching functions (for rho and w points)
        - angle between XI-axis and east
        '''
        load_position_fields = [
            'lon_rho', 'lat_rho', 
            'lat_u', 'lat_v', 
            'lon_u', 'lon_v',
            'h', 'angle',
            'Cs_r', 'Cs_w', 'hc',
        ]
        with open_roms_dataset(path, 'r') as ncdata:
            grid_fields = {}
            for name in load_position_fields:
                if name not in ncdata.variables:
                    raise TypeError(f'{name} is not available in {path}.')
                # Ellipsis selects a whole variable, including scalar metadata.
                grid_fields[name] = read_roms_values(ncdata.variables[name], Ellipsis)

            vstretching = get_roms_vstretch(ncdata)
            s_rho, s_w = read_roms_s_coordinates(ncdata, vstretching=vstretching)
            if vstretching is None:
                raise TypeError(f'Vstretching/Vstretch is not available in {path}.')

            # True on land. Round first: MET's NorKyst v3 files are written with lossy compression and store
            # some water points as 1.0000038, which a plain bool() would count as land
            for load in ('u', 'v', 'rho'):
                mask = read_roms_values(ncdata.variables[f'mask_{load}'], slice(None))
                grid_fields[f'{load}_mask'] = np.round(np.asarray(mask)) == 0

        self.h_rho = grid_fields.pop('h')
        for name, data in grid_fields.items():
            setattr(self, name, data)
        self.Vstretch = vstretching
        self.s_rho, self.s_w = s_rho, s_w

    def get_x_y_z(self):
        '''
        compute z at each S level for mean sealevel, project roms lon,lat to desired projection
        '''
        self.x_rho, self.y_rho = self.Proj(self.lon_rho, self.lat_rho, inverse=False)
        self.x_u,   self.y_u   = self.Proj(self.lon_u,   self.lat_u,   inverse=False)
        self.x_v,   self.y_v   = self.Proj(self.lon_v,   self.lat_v,   inverse=False)

# Each ROMS setup will have its own quirks w/respect to finding data, these quirks should be adressed in these subclasses
class METNorKystV2(ROMSbase):
    '''
    Routines to check if MET-NorKyst data is available
    '''
    def __str__(self):
        return 'Met Norway NorKyst version 2'

    def test_day(self, date):
        '''
        Check if the file exists that day, and that it has enough data
        '''
        file = self.get_norkyst_url(date)
        self.test_ncfile(file)
        return file

    def get_norkyst_url(self, date):
        '''
        Give it a date, and you will get the corresponding url in return
        '''
        https       = 'https://thredds.met.no/thredds/dodsC/fou-hi/new_norkyst800m/his/ocean_his.an.'
        year        = str(date.year)
        month       = '{:02d}'.format(date.month)
        day         = '{:02d}'.format(date.day)
        return f'{https}{year}{month}{day}.nc'

    def test_ncfile(self, file):
        try:
            with Dataset(file, 'r') as d:
                if len(get_roms_time_variable(d)) < 24:
                    raise NoAvailableData(f'{file} does not have a complete timeseries, discard the date.')
        except:
            raise NoAvailableData

class METNorKystV3(ROMSbase):
    '''Routines to check if MET-NorKyst v3 data is available'''
    def __str__(self):
        return 'MET Norway NorKyst version 3'

    def test_day(self, date):
        '''
        Check if the file exists that day, and that it has enough data
        '''
        file = self.get_norkyst_url(date)
        self.test_ncfile(file)
        return file

    def get_norkyst_url(self, date):
        '''
        Operational NorKyst v3 on the native staggered ROMS C-grid.
        '''
        https = 'https://thredds.met.no/thredds/dodsC/fou-hi/new_norkyst800m/norkyst_v3_test/his/'
        year = str(date.year)
        month = f'{date.month:02d}'
        day = f'{date.day:02d}'
        return (f'{https}{year}/{month}/{day}/'
                f'norkyst800_his_sdepth_{year}{month}{day}T00Z_m00_AN.nc')
    
    def test_ncfile(self, file):
        try:
            with Dataset(file, 'r') as d:
                if len(get_roms_time_variable(d)) < 24:
                    raise NoAvailableData(f'{file} does not have a complete timeseries, discard the date.')
        except:
            raise NoAvailableData

class METNorKystV3Hindcast(METNorKystV3):
    """Postprocessed sdepth NorKyst v3: collocated, geographic velocities.

    Keeps the native ROMS grid/interpolator API.  The physical source arrays
    have shape (time, s_rho, Y, X) for 3-D fields and (time, Y, X) for 2-D.
    """
    source_adapter = NORKYST_V3_HINDCAST

    def __str__(self):
        return 'MET Norway NorKyst version 3 hindcast (sdepth)'

    def get_norkyst_url(self, date):
        base = 'https://thredds.met.no/thredds/dodsC/romshindcast/norkyst_v3/sdepth'
        return (f'{base}/{date.year}/{date.month:02d}/'
                f'norkyst800-{date.year}{date.month:02d}{date.day:02d}.nc')

    def load_grid_from_nc(self, path):
        """Read the one collocated source grid exactly once per setup."""
        with Dataset(path, 'r') as nc:
            required = ('lon', 'lat', 'h', 'sea_mask', 'Cs_r', 'Cs_w', 'hc')
            absent = [name for name in required if name not in nc.variables]
            if absent:
                raise ValueError(f'NorKyst v3 hindcast is missing {absent}: {path}')
            for name in ('lon', 'lat', 'h', 'sea_mask'):
                if tuple(nc.variables[name].dimensions) != ('Y', 'X'):
                    raise ValueError(f'Hindcast {name} must have (Y, X) dimensions')
            for axis, curve in (('s_rho', 'Cs_r'), ('s_w', 'Cs_w')):
                for name in (axis, curve):
                    if name in nc.variables and tuple(nc.variables[name].dimensions) != (axis,):
                        raise ValueError(f'Hindcast {name} must have ({axis},) dimensions')
            s_rho, s_w = read_roms_s_coordinates(nc)
            self.lon_rho = nc.variables['lon'][:]
            self.lat_rho = nc.variables['lat'][:]
            self.h_rho = nc.variables['h'][:]
            self.rho_mask = np.asarray(nc.variables['sea_mask'][:]) != 1
            for name in ('Cs_r', 'Cs_w'):
                setattr(self, name, nc.variables[name][:])
            # hc is a scalar NetCDF variable: use [()], not [:].
            self.hc = nc.variables['hc'][()]

        self.s_rho, self.s_w = s_rho, s_w
        self._hindcast_grid_path = path
        # Aliases, not copies; ROMSCropper and N4ROMS already know these names.
        self.lon_u = self.lon_v = self.lon_rho
        self.lat_u = self.lat_v = self.lat_rho
        self.u_mask = self.v_mask = self.rho_mask

    def load_grid(self, *args, **kwargs):
        """Build the effective wet mask before interpolation weights or MatchTopo.

        A hindcast field can be masked even where static sea_mask == 1.
        Open the already selected source file once more and only read the
        requested spatial crop at the first timestep; no full-domain reads.
        """
        super().load_grid(*args, **kwargs)
        window = (slice(self.m_ri, self.x_ri + 1),
                  slice(self.m_rj, self.x_rj + 1))
        with Dataset(self._hindcast_grid_path, 'r') as nc:
            self._hindcast_wet_crop = probe_hindcast_wet_crop(
                nc, window, self.rho_mask[window], self.h_rho[window]
            )
        n_static = int((~self.rho_mask[window]).sum())
        n_valid = int(self._hindcast_wet_crop.sum())
        print(f'  - Hindcast effective wet mask: {n_valid} / '
              f'{n_static} static ocean source cells are valid for all fields')

    def get_x_y_z(self):
        # One projection call rather than three, because all points coincide.
        self.x_rho, self.y_rho = self.Proj(self.lon_rho, self.lat_rho, inverse=False)
        self.x_u = self.x_v = self.x_rho
        self.y_u = self.y_v = self.y_rho

    @property
    def h_u(self):
        return self.h_rho

    @property
    def h_v(self):
        return self.h_rho

    @property
    def z_u(self):
        return self.z_rho

    @property
    def z_v(self):
        return self.z_rho

    @cached_property
    def _cropped_sigma_thickness(self):
        """Sigma thicknesses in the crop only; avoid full-domain 41-layer arrays."""
        depth = np.asarray(self.h_rho[
            self.m_ri:self.x_ri + 1, self.m_rj:self.x_rj + 1])
        # Land may have zero or missing depth; never divide by it. Those
        # values are excluded later by the existing source land mask.
        wet = np.isfinite(depth) & (depth > 0)
        safe_depth = np.where(wet, depth, 1.)
        s = np.asarray(self.s_w)[:, None, None]
        cs = np.asarray(self.Cs_w)[:, None, None]
        sw = ((self.hc * s + safe_depth[None, :, :] * cs)
              / (self.hc + safe_depth[None, :, :]))
        interfaces = safe_depth[None, :, :] * sw
        weights = np.diff(interfaces, axis=0) / safe_depth[None, :, :]
        return np.where(wet[None, :, :], weights, 0.)

    @property
    def cropped_dsigma_u(self):
        return self._cropped_sigma_thickness

    @property
    def cropped_dsigma_v(self):
        return self._cropped_sigma_thickness

class NorShelf(ROMSbase):
    '''
    for accessing NorShelf data
    '''
    def __str__(self):
        if self.avg:
            return 'NorShelf daily values'

        else:
            return 'NorShelf hourly values'

    def __init__(self, avg = False):
        '''
        Access NorShelf grid data, will by default try to load hourly values. Set avg to True if you want daily averages.
        '''
        self.avg  = avg
        self.min_len = 24
        if self.avg:
            self.min_len = 1

    def test_day(self, date):
        '''
        Load norshelf path.
        - norshelf is a forecast model, so we sometimes get more dates there than with norkyst
        '''
        file = self.get_norshelf_day_url(date)

        # Test if the data is good
        forecast_nr = 0
        while True:
            try:
                try:
                   d  = Dataset(file, 'r')
                except:
                    raise NoAvailableData

                if len(get_roms_time_variable(d)) < self.min_len:  # Check to see if empty
                    raise NoAvailableData
                else:
                    break

            except NoAvailableData:
                forecast_nr +=1
                file = self.get_norshelf_fc_url(date-timedelta(days=forecast_nr))

            if forecast_nr > 3:
                raise NoAvailableData

        d.close()
        return file

    def get_norshelf_fc_url(self, date):
        '''
        Give it a date, and you will get the corresponding url in return
        '''
        date = date-timedelta(days=1) # minus since this is a forecast, see *_dat_* file for best data
        if self.avg:
            https = "https://thredds.met.no/thredds/dodsC/sea_norshelf_files/norshelf_avg_fc_"
        else:
            https = "https://thredds.met.no/thredds/dodsC/sea_norshelf_files/norshelf_qck_fc_"
        return https + "{0.year}{0.month:02}{0.day:02}".format(date) + "T00Z.nc"

    def get_norshelf_day_url(self, date):
        '''
        Give it a date, and you will get the corresponding url in return
        '''
        if self.avg:
            https = "https://thredds.met.no/thredds/dodsC/sea_norshelf_files/norshelf_avg_an_"
        else:
            https = "https://thredds.met.no/thredds/dodsC/sea_norshelf_files/norshelf_qck_an_"
        return https+ "{0.year}{0.month:02}{0.day:02}".format(date) + "T00Z.nc"

class IMRLocalHistory(ROMSbase):
    """Find daily HI history files in a local archive."""

    @cached_property
    def all_local_norkyst_files(self):
        print(f'- Looking for HI history files under {self.local_folder}')
        return [os.path.join(folder, name)
                for folder, _, names in os.walk(self.local_folder)
                for name in names if '.nc' in name]

    @property
    def all_local_files(self):
        return self.all_local_norkyst_files

    def get_local(self, date):
        return self._connect_date_to_file(self.all_local_files, date)

    def get_norkyst_local(self, date):
        return self.get_local(date)

    def test_day(self, date):
        file = self.get_norkyst_local(date)
        self.test_ncfile(file)
        return file

    def test_ncfile(self, file):
        try:
            with Dataset(file, 'r') as nc:
                records = len(get_roms_time_variable(nc))
        except (OSError, ValueError) as exc:
            raise NoAvailableData(f'Could not read HI ROMS records in {file}') from exc
        if records < 24:
            raise NoAvailableData(f'{file} does not have a complete timeseries')

    def _connect_date_to_file(self, all_ncfiles, date):
        day = date.strftime('%Y%m%d')
        for path in all_ncfiles:
            interval = os.path.basename(path).rsplit('_', 1)[-1]
            if day in interval.split('-', 1)[0]:
                return path
        raise NoAvailableData(f'No HI ROMS file starts on {date.date()} under {self.local_folder}')


class IMRNorFjords(IMRLocalHistory):
    """NorFjords history in local storage."""

    local_folder = '/cluster/work/projects/nn9238k/norfjords/'

    def __str__(self):
        return 'Havforskningsinstituttet Norfjords simulations'


class IMRNorKystv3(IMRLocalHistory):
    """NorKyst v3 history in local storage."""

    local_folder = '/cluster/work/projects/nn9238k/norkyst/'

    def __str__(self):
        return 'Havforskningsinstituttet NorKyst v3 simulations'


class IMRHistoryS3(ROMSbase):
    """Use the native ROMS grid with HI history objects."""

    def __init__(self, s3_prefix, filename_prefix=None, *, year_folders=True):
        if not isinstance(s3_prefix, str) or not s3_prefix.startswith('s3://'):
            raise InputError('Specify the HI archive folder as s3://bucket/prefix')
        s3_prefix = s3_prefix[5:].rstrip('/')
        bucket, _, folder = s3_prefix.partition('/')
        if not bucket or not folder:
            raise InputError('Specify the HI archive folder as s3://bucket/prefix')
        self.s3_prefix = f's3://{s3_prefix}'
        self.filename_prefix = filename_prefix
        self.year_folders = year_folders
        self._objects_by_folder = {}

    def files_between(self, start, stop):
        """Find daily history objects intersecting [start, stop)."""
        if stop <= start:
            raise ValueError('The end of the ROMS search must follow its start')
        folders = [self.s3_prefix]
        if self.year_folders:
            # January 1 at 00:00 can be stored in the file opened on December 31.
            first_year = (start - timedelta(days=1)).year
            last_year = (stop - timedelta(microseconds=1)).year
            folders = [f'{self.s3_prefix}/{year}' for year in range(first_year, last_year + 1)]
        matches = []
        for folder in folders:
            if folder not in self._objects_by_folder:
                self._objects_by_folder[folder] = tuple(history_objects(folder, self.filename_prefix))
            matches.extend(obj for obj in self._objects_by_folder[folder]
                           if obj[1] >= start and obj[0] < stop)
        if not matches:
            raise NoAvailableData(f'No HI history objects in {self.s3_prefix} for {start} to {stop}')
        if len({series for _, _, series, _ in matches}) > 1:
            raise InputError(f'Multiple ROMS series under {self.s3_prefix}. '
                             'Choose a single grid with s3_prefix or filename_prefix.')
        # Give a later starting file precedence at overlapping timestamps.
        return [path for _, _, _, path in sorted(matches)]

    def test_day(self, date):
        start = datetime(date.year, date.month, date.day)
        stop = start + timedelta(days=1)
        for path in reversed(self.files_between(start, stop)):
            with open_roms_dataset(path) as nc:
                # Filenames narrow the search. The clock identifies usable records.
                times = read_roms_datetimes(nc)
                if np.any((times >= start) & (times < stop)):
                    return path
        raise NoAvailableData(f'No HI ROMS records on {start.date()} in {self.s3_prefix}')


class IMRNorKystS3(IMRHistoryS3):
    """NorKyst history files in HI's S3 archive."""

    def __init__(self, s3_prefix=None, *, filename_prefix=None, year_folders=True):
        if s3_prefix is None:
            s3_prefix = 's3://osea-roms/Norkyst/his'
            if filename_prefix is None:
                filename_prefix = 'norkyst_800m_his.nc4_'
        super().__init__(s3_prefix, filename_prefix, year_folders=year_folders)

    def __str__(self):
        return 'Havforskningsinstituttet NorKyst history (S3)'


class IMRNorFjordsS3(IMRHistoryS3):
    """NorFjords history files for a named configuration or custom S3 folder."""

    def __init__(self, configuration=None, *, s3_prefix=None, filename_prefix=None,
                 year_folders=True):
        if isinstance(configuration, str) and configuration.startswith('s3://') and s3_prefix is None:
            s3_prefix, configuration = configuration, None
        if s3_prefix is None:
            if isinstance(configuration, str):
                configuration = configuration.removesuffix('/')
            if not isinstance(configuration, str) or not re.fullmatch(
                    r'[A-Za-z0-9][A-Za-z0-9_-]*', configuration):
                raise InputError("Choose a NorFjords configuration such as 'A01_v3'")
            s3_prefix = f's3://osea-roms/Norfjords/{configuration}/his'
            if filename_prefix is None:
                filename_prefix = 'norfjords_160m_his.nc4_'
        elif configuration is not None:
            raise InputError('Choose either a NorFjords configuration or an explicit s3_prefix')
        self.configuration = configuration
        super().__init__(s3_prefix, filename_prefix, year_folders=year_folders)

    def __str__(self):
        domain = self.configuration if self.configuration is not None else self.s3_prefix
        return f'Havforskningsinstituttet NorFjords {domain} history (S3)'


# Methods for downloading data from a ROMS output file and preparing them to be interpolated to FVCOM
class RomsDownloader:
    '''
    Routine that downloads data. It will automatically stop and wait if the thredds server goes down / the data we need is temporarily unavailable
    '''
    # Keep the historical entry point: downstream code and tests call this.
    @staticmethod
    def _is_retryable_roms_io_error(exc):
        """Same bounded classification as MetCoOp: DAP/curl are transient."""
        return not isinstance(exc, PermissionError) and is_retryable_netcdf_error(exc)

    @contextmanager
    def reuse_roms_datasets(self):
        """Keep at most one ROMS source file open during a serial pass.

        No global cache: parallel workers and standalone reads remain isolated.
        All users of RomsDownloader (nesting and restart) share this behavior.
        """
        if getattr(self, '_roms_reader_cache', None) is not None:
            raise RuntimeError('Nested ROMS Dataset reuse scopes are not supported')
        pool = SourcePool(open_roms_dataset, max_open=1, mode=None)
        self._roms_reader_cache = pool
        try:
            yield self
        finally:
            self._roms_reader_cache = None
            pool.close()

    @contextmanager
    def _roms_dataset(self, filepath):
        """Use the shared connection context, with damage-aware eviction."""
        pool = getattr(self, '_roms_reader_cache', None)
        with source_dataset(filepath, open_roms_dataset, pool=pool,
                            classifier=self._is_retryable_roms_io_error) as nc:
            yield nc

    def read_timestep(self, index_here, filepath, variables=None, sigma=None,
                      *, max_retries=5, retry_delay=30):
        """Read a single ROMS timestep with shared bounded NetCDF/DAP retry."""
        if variables is None:
            variables = ['salt', 'temp', 'zeta', 'u', 'v', 'ua', 'va']
        return retry_read(
            lambda: self._load_roms_data(index_here, filepath, variables, sigma),
            max_retries=max_retries, retry_delay=retry_delay,
            classifier=self._is_retryable_roms_io_error,
            sleep=time_mod.sleep,
            failure_message=(f'Could not read ROMS timestep {index_here} '
                             f'from {filepath!s}'),
            log_prefix=f'  - ROMS I/O error for {filepath}',
        )

    def _load_roms_data(self, index_here, filepath, variables = ['salt', 'temp', 'zeta', 'u', 'v', 'ua', 'va'], sigma = None):
        '''
        Dumps roms data from the netcdf file and prepare for interpolation
        - how we access the ROMS data may depend on the interpolation method?
        '''
        supported = ['salt', 'temp', 'zeta', 'u', 'v', 'ua', 'va']
        timestep = ROMSTimeStep(index_here)
        adapter = getattr(self.N4, 'source_adapter', None)
        # Only the file names change; downstream code still uses salt/temp/u/v.
        def field(logical):
            return adapter.field(logical) if adapter is not None else logical

        with self._roms_dataset(filepath) as nc:
            def read(logical, key):
                return read_roms_values(nc[field(logical)], key)

            for var in variables:
                if var not in supported:
                    raise InputError(f'The variable: "{var}" is not supported by RomsDownloader')

            rho = (slice(self.N4.m_ri, self.N4.x_ri + 1),
                   slice(self.N4.m_rj, self.N4.x_rj + 1))
            # Hydrography-only restarts carry just the rho crop.
            if 'u' in variables or 'ua' in variables:
                u_slice = (slice(self.N4.m_ui, self.N4.x_ui + 1),
                           slice(self.N4.m_uj, self.N4.x_uj + 1))
            if 'v' in variables or 'va' in variables:
                v_slice = (slice(self.N4.m_vi, self.N4.x_vi + 1),
                           slice(self.N4.m_vj, self.N4.x_vj + 1))
            level = slice(None) if sigma is None else sigma

            if 'salt' in variables:
                timestep.salt = read('salt', (index_here, level, *rho))
            if 'temp' in variables:
                timestep.temp = read('temp', (index_here, level, *rho))
            if 'zeta' in variables:
                timestep.zeta = read('zeta', (index_here, *rho))
            if 'u' in variables:
                timestep.u = read('u', (index_here, slice(None), *u_slice))
            if 'v' in variables:
                timestep.v = read('v', (index_here, slice(None), *v_slice))

            if 'ua' in variables:
                if field('ubar') in nc.variables:
                    timestep.ua = read('ubar', (index_here, *u_slice))
                else:
                    timestep.ua = np.sum(timestep.u * self.N4.cropped_dsigma_u, axis=0)
            if 'va' in variables:
                if field('vbar') in nc.variables:
                    timestep.va = read('vbar', (index_here, *v_slice))
                else:
                    timestep.va = np.sum(timestep.v * self.N4.cropped_dsigma_v, axis=0)

        return timestep

    def crop_and_transpose(self, timestep, variables = ['salt', 'temp', 'zeta', 'u', 'v', 'ua', 'va']):
        '''
        Re-shape downloaded field to fit the interpolation method
        '''
        if 'salt' in variables:
            timestep.salt = timestep.salt[:, self.N4.cropped_rho_mask].transpose()
        if 'temp' in variables:
            timestep.temp = timestep.temp[:, self.N4.cropped_rho_mask].transpose()
        if 'zeta' in variables:
            timestep.zeta = timestep.zeta[self.N4.cropped_rho_mask].transpose()
        if 'u' in variables:
            timestep.u    = timestep.u[:, self.N4.cropped_u_mask].transpose()
        if 'v' in variables:
            timestep.v    = timestep.v[:, self.N4.cropped_v_mask].transpose()
        if 'ua' in variables:
            timestep.ua   = timestep.ua[self.N4.cropped_u_mask].transpose()
        if 'va' in variables:
            timestep.va   = timestep.va[self.N4.cropped_v_mask].transpose()
        return timestep

    def adjust_uv(self, timestep):
        '''
        Convert source velocities to FVCOM's lat/lon or projected axes.
        '''
        adapter = getattr(self.N4, 'source_adapter', None)
        frame = adapter.velocity_frame if adapter is not None else 'grid'
        if frame == 'grid':
            # Native ROMS xi/eta components need rotation to east/north.
            timestep.u, timestep.v = self._rotate_to_latlon(timestep.u, timestep.v, self.N4.angle)
            timestep.ua, timestep.va = self._rotate_to_latlon(timestep.ua, timestep.va, self.N4.angle)
        elif frame != 'east_north':
            raise ValueError(f'Unsupported ROMS velocity frame: {frame}')

        # The hindcast already has geographic components. Both formats still
        # need geographic-to-UTM rotation when FVCOM is in a projected CRS.
        if not self.latlon:
            timestep.u, timestep.v   = self._rotate_from_latlon(timestep.u, timestep.v, self.N4.cell_utm_angle)
            timestep.ua, timestep.va = self._rotate_from_latlon(timestep.ua, timestep.va, self.N4.cell_utm_angle)
        return timestep

    def _rotate_to_latlon(self, u, v, angle):
        '''
        Rotates vectors from (x', y') system to (lon, lat)
        '''
        unew = u*np.cos(angle) - v*np.sin(angle)
        vnew = u*np.sin(angle) + v*np.cos(angle)
        return unew, vnew

    def _rotate_from_latlon(self, u, v, angle):
        '''
        Rotates vectors from (lon, lat) system to (x', y')
        '''
        unew =  u*np.cos(angle) + v*np.sin(angle)
        vnew = -u*np.sin(angle) + v*np.cos(angle)
        return unew, vnew

@dataclass
class ROMSTimeStep:
    '''
    Fields we expect in other routines from this field
    '''
    netcdf_target_index: int
    salt: np.ndarray = field(default_factory=lambda: np.array([0, 0, 0]))
    temp: np.ndarray = field(default_factory=lambda: np.array([0, 0, 0]))
    u: np.ndarray = field(default_factory=lambda: np.array([0, 0, 0]))
    v: np.ndarray = field(default_factory=lambda: np.array([0, 0, 0]))
    ua: np.ndarray = field(default_factory=lambda: np.array([0, 0, 0]))
    va: np.ndarray = field(default_factory=lambda: np.array([0, 0, 0]))

class NoAvailableData(Exception): pass
class InputError(Exception): pass
