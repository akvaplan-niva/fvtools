# ----------------------------------------------------------------------------------
#              Dump data from a ROMS run to a FVCOM restart file
# ----------------------------------------------------------------------------------
import netCDF4
import numpy as np
import fvtools.setup.nesting.roms as rn
import fvtools.interpolators.vertical_interpolation as vi

from datetime import timedelta
from fvtools.util.kdtree import KDTree
from fvtools.interpolators.barotropic import correct_fvcom_barotropic
from fvtools.grid.fvcom_grd import FVCOM_grid
from fvtools.grid.roms_grid import (
    get_roms_grid, open_roms_dataset, read_roms_datetimes, read_roms_values,
    IMRHistoryS3, RomsDownloader, ROMSTimeStep,
)
from fvtools.interpolators.roms_interpolators import N4ROMS, LinearInterpolation


from ._helpers.empty_initial import make_initial_file
from ._helpers.restart_io import atomic_update_restart
from ._helpers.fields import ROMS_TO_FVCOM
from .continuity import (
    apply_initial_continuity, select_time_indices, quadratic_eta_tendency,
)

def main(restartfile=None, restart_date=None, fvcom_grid='M.npy', mother=None,
         uv=False, latlon=False, *, continuity_correction=False,
         continuity_options=None):
    '''
    Interpolate hydrographic properties from the ROMS mother model to be used as initial conditions for the FVCOM model.
    ---

    restartfile  - restart file formatted for FVCOM
    _or_
    restart_date - time (date string 'yyyy-mm-dd-hh') to create a new restart file

    mother       - 'NKv2' or 'NKv3' for NorKyst-800
                   'H-NS' for hourly- or 'D-NS' for daily averaged NorShelf 2.4km files
                   'IMR-NK-S3' for NorKyst history or a configured ROMS reader such as IMRNorFjordsS3(s3_prefix)
    uv           - set True if you want to interpolate velocity fields to the mesh
    proj         - set projection, default: epsg:32633 (UTM33)
    '''
    if restartfile is None and restart_date is None:
        raise ValueError('You need to spesify the restart file to overwrite, or the date you want to restart from (for making a new restartfile)')
    if continuity_correction and not uv:
        raise ValueError('continuity_correction requires uv=True')

    print('Load the FVCOM grid ')
    M = FVCOM_grid(fvcom_grid)

    if restart_date is not None:
        print('  - make an empty restart file')
        restartfile = make_initial_file(M, restart_date, obc_type = 3)

    # FVCOM and ROMS grid objects
    ROMS = get_roms_grid(mother)

    print(f'\nInterpolate data from {ROMS} to {restartfile}\n---')
    ROMS.Proj = M.Proj

    # Fields we will interpolate to the restart file
    if uv:
        coords = ['rho','u','v']
        variables = ['salt', 'temp', 'zeta', 'u', 'v', 'ua', 'va']

    else:
        coords    = ['rho']
        variables = ['salt', 'temp', 'zeta']

    # Load a part of the ROMS grid covering the FVCOM domain
    with netCDF4.Dataset(restartfile) as nc:
        date = netCDF4.num2date(nc['time'][0], units = nc['time'].units, only_use_cftime_datetimes=False, only_use_python_datetimes=False)
        ROMS.load_grid(M.x, M.y, date = date)

    # Interpolation coefficients
    print('\nCompute interpolation coefficients')
    N4 = N4ROMSRESTART(ROMS, x = M.x, y = M.y, tri = M.tri, uv = uv, land_check = False, latlon = latlon)
    N4.nearest4()

    # Land correction (we can't use ROMS land points)
    print('    - Adjust interpolation coefficients to remove land')
    N4.rho_index, N4.rho_coef = N4.correct_land(
        N4.rho_index, N4.rho_coef, 
        ROMS.cropped_x_rho, ROMS.cropped_y_rho, 
        M.x, M.y, 
        ROMS.Land_rho
        )
    
    if uv:
        N4.u_index, N4.u_coef = N4.correct_land(
            N4.u_index, N4.u_coef, 
            ROMS.cropped_x_u, ROMS.cropped_y_u, 
            M.xc, M.yc, 
            ROMS.Land_u, 
            zero = True
            )
        N4.v_index, N4.v_coef = N4.correct_land(
            N4.v_index, N4.v_coef, 
            ROMS.cropped_x_v, ROMS.cropped_y_v, 
            M.xc, M.yc, 
            ROMS.Land_v, 
            zero = True
            )

    # Update FVCOM depth and ROMS depth with sea surface perturbation (i.e. tides ++) 
    # before finding vertical interpolation weights
    N4.FV     = M
    N4.ROMS   = ROMS
    
    print('\nUpdate zeta in domain (needed for vertical interpolation)')
    # A restart needs one ROMS timestep.  The full rho-grid zeta is also
    # needed to calculate ROMS layer depths, whereas the downloaded fields
    # are cropped for horizontal interpolation.
    Restarter = Roms2FVCOMRestart(restartfile, N4, M.tri, variables, latlon, verbose=False)
    Restarter.fvcom_grid = M
    with Restarter.reuse_roms_datasets():
        full_zeta = Restarter.z
        ROMS.zeta = full_zeta
        timestep = Restarter.download(variables=variables, full_zeta=full_zeta)
        eta_tendency = (
            Restarter.interpolate_eta_tendency(full_zeta)
            if continuity_correction else None
        )

    # Compute FVCOM water-column depths using the unmodified, cropped zeta.
    M.zeta = np.sum(timestep.zeta[N4.rho_index] * N4.rho_coef, axis=1)
    N4.h = M.d
    N4.FV = M
    N4.ROMS.z = timestep.zeta  # Preserve the previous restart depth setup.

    print('\nVertical interpolation coefficients')
    N4 = vi.add_vertical_interpolation2N4(N4, coords=coords)

    # Rebuild only the lightweight interpolation metadata, not the source
    # file list or ROMS timestep.  dump() modifies the timestep in place.
    Restarter.N4 = N4.dump()
    print('\nInterpolate and store ROMS hydrography to the FVCOM restart file')
    if eta_tendency is None:
        Restarter.dump(timestep, variables=variables)
    else:
        Restarter.dump(
            timestep, variables=variables, eta_tendency=eta_tendency,
            continuity_options=continuity_options,
        )
    print('\nFin.')

class N4DEPTH:
    '''
    The FVCOM depth is "not negotiable" in FVCOM restart files, thus we set it to the FVCOM depth
    '''
    @property
    def fvcom_rho_dpt(self):
        return self.h
    
    @property
    def fvcom_u_dpt(self):
        return self.hc

    @property
    def fvcom_v_dpt(self): 
        return self.hc

class N4ROMSRESTART(N4ROMS, N4DEPTH):
    def __init__(self, ROMS, x = None, y = None, tri = None, h = None, uv = False, land_check=False, latlon = False):
        '''
        Initialize empty attributes
        - h is necessary by the time this object is passed to vertical_interpolation.py
        '''
        self.x, self.y, self.tri, self.h = x, y, tri, h
        self.uv = uv
        self.latlon = latlon
        self.land_check = land_check
        self.ROMS = ROMS

    @property
    def h(self):
        '''
        fvcom watercolumn depth at nodes
        '''
        if not hasattr(self, '_h'):
            raise ValueError('You must specify h')
        return self._h
    
    @h.setter
    def h(self, var):
        '''
        fvcom watercolumn depth at cells
        '''
        self._h = var

    @property
    def hc(self):
        return np.mean(self.h[self.tri], axis=1)

    def correct_land(self, index, coef, x_source, y_source, fvcom_x, fvcom_y, LandMask, zero = False):
        '''
        Remove points completely covered by land.
        - points partially covered by land will use those values instead
        '''
        _coef, _index, _land = self._nullify_land_points(coef, index, LandMask)
        nearest_ocean = self._find_nearest_ocean_neighbor(x_source, y_source, fvcom_x, fvcom_y, LandMask)

        # Overwrite indices at points completely covered by arome land
        _index[_land, :] = nearest_ocean[_land][:, None]

        # Set land weight to something
        if not zero:
            _coef[_land, :] = 0.25
        else:
            _coef[_land, :] = 0.0 # used for velocities when we deal with ROMS data in restart files

        return _index, _coef

    @staticmethod
    def _nullify_land_points(coef, index, LandMask):
        '''
        Identify land points, these must be removed for the radiation field interpolation
        '''
        # Copy to not mess up anything inadvertibly :)
        _index = np.copy(index)
        _coef  = np.copy(coef)

        # Set weight of land points to zero and re-normalize
        landbool = LandMask[_index]
        _coef[landbool] = 0
        _coef = _coef/np.sum(_coef,axis=1)[:,None]

        # Identify points completely covered by land
        _land = np.where(np.isnan(_coef[:,0]))[0]

        return _coef, _index, _land

    @staticmethod
    def _find_nearest_ocean_neighbor(x_source, y_source, fvcom_x, fvcom_y, LandMask):
        '''
        replace land point with nearest ocean neighbor
        '''
        # Create a tree referencing ocean points
        ocean_tree  = KDTree(np.array([x_source[LandMask==False], y_source[LandMask==False]]).transpose())
        source_tree = KDTree(np.array([x_source, y_source]).T)

        # Nearest ocean point to all FVCOM points
        _, _nearest_ocean = ocean_tree.query(np.array([fvcom_x, fvcom_y]).transpose())
        nearest_ocean_x = x_source[LandMask==False][_nearest_ocean]
        nearest_ocean_y = y_source[LandMask==False][_nearest_ocean]

        # With same indexing as the rest of source
        _, nearest_ocean = source_tree.query(np.array([nearest_ocean_x, nearest_ocean_y]).transpose())
        return nearest_ocean

class Roms2FVCOMRestart(RomsDownloader, LinearInterpolation):
    '''
    Class writing data to restart-file.
    - Downloading ROMS data
    - Interpolating to FVCOM
    '''
    def __init__(self, restartfile, N4, tri, variables, latlon, verbose = False):
        '''
        outfile: Name of file to write to
        time:    list of timesteps to write to
        path:    list of path to file to read timestep from
        index:   list of indices to read from file for each timestep
        N4:      Class with Nearest4 interpolation coefficients
        '''
        self.restartfile = restartfile
        self.variables = variables
        self.latlon = latlon
        self.N4 = N4.dump()
        self.ROMS = N4.ROMS

        with netCDF4.Dataset(restartfile) as nc:
            self.restart_time = netCDF4.num2date(nc['time'][0], units = nc['time'].units, only_use_cftime_datetimes=False, only_use_python_datetimes=False)
        self.find_roms_to_start_from(verbose)

    @property
    def z(self):
        """Read zeta on the complete ROMS rho grid for vertical coordinates.

        When called inside reuse_roms_datasets(), reuse the same Dataset as
        read_timestep() instead of opening a second THREDDS connection.
        """
        with self._roms_dataset(self.path) as nc:
            return read_roms_values(nc['zeta'], (self.index_here, slice(None), slice(None)))

    def download(self, variables=None, *, full_zeta=None):
        """Read and crop one ROMS timestep.

        full_zeta, if supplied, is the already-loaded *complete* rho-grid
        field used for depth calculations.  Reuse its corresponding cropped
        slice instead of fetching zeta twice from THREDDS.  The default path
        retains the original behavior for callers of download().
        """
        if variables is None:
            variables = ['salt', 'temp', 'zeta', 'u', 'v', 'ua', 'va']
        read_variables = (
            [name for name in variables if name != 'zeta']
            if full_zeta is not None else variables
        )
        timestep = self.read_timestep(
            self.index_here, self.path, variables=read_variables,
        )
        if full_zeta is not None and 'zeta' in variables:
            # Match RomsDownloader._load_roms_data's exact rho crop.  Let
            # crop_and_transpose apply the existing ROMS land/target mask.
            timestep.zeta = full_zeta[
                self.N4.m_ri:self.N4.x_ri + 1,
                self.N4.m_rj:self.N4.x_rj + 1,
            ]
        return self.crop_and_transpose(timestep, variables=variables)

    def interpolate_eta_tendency(self, full_zeta):
        """Interpolate three parent SSH records and differentiate at restart time.

        The exact restart-time full-grid zeta already read for vertical
        coordinates is reused. Only the other two selected records are read.
        """
        selected = select_time_indices(
            self.source_times, self.restart_source_time, count=3)
        offsets = (self.source_times[selected] - self.restart_source_time) * 86400.0
        samples = []
        for source_index in selected:
            path = self.source_paths[int(source_index)]
            record = int(self.source_indices[int(source_index)])
            if path == self.path and record == self.index_here:
                timestep = ROMSTimeStep(record)
                timestep.zeta = full_zeta[
                    self.N4.m_ri:self.N4.x_ri + 1,
                    self.N4.m_rj:self.N4.x_rj + 1,
                ]
            else:
                timestep = self.read_timestep(record, path, variables=['zeta'])
            timestep = self.crop_and_transpose(timestep, variables=['zeta'])
            timestep = self.horizontal_interpolation(
                timestep, variables=['zeta'])
            samples.append(np.asarray(np.ma.filled(
                np.ma.asarray(timestep.zeta, dtype=np.float64), np.nan)))

        self.continuity_parent_times = self.source_times[selected].copy()
        return quadratic_eta_tendency(offsets, np.stack(samples), 0.0)

    def dump(self, timestep, variables = ['salt', 'temp', 'zeta', 'u', 'v', 'ua', 'va'],
             *, eta_tendency=None, continuity_options=None):
        '''
        Download all required fields from the thredds server
        '''
        timestep = self.horizontal_interpolation(timestep, variables = variables)
        timestep = self.vertical_interpolation(timestep, variables = variables)
        if 'u' in variables or 'v' in variables or 'ua' in variables or 'va' in variables:
            timestep = self.adjust_uv(timestep) # adjust from (xi, eta) to (lon, lat) - and then to (x,y) in utm if self.latlon=False
        self.write_to_restart(
            timestep, variables=variables, eta_tendency=eta_tendency,
            continuity_options=continuity_options,
        )

    def write_to_restart(self, timestep, variables = ['salt', 'temp', 'zeta', 'u', 'v', 'ua', 'va'],
                         *, eta_tendency=None, continuity_options=None):
        '''
        Dump the fields to the restart file
        '''
        with atomic_update_restart(self.restartfile) as nc:
            # Only after horizontal and vertical interpolation plus rotation.
            # Use the target grid sigma interfaces, not a simple layer mean.
            if {'u', 'v', 'ua', 'va'}.issubset(variables):
                timestep.u, timestep.v = correct_fvcom_barotropic(
                    timestep.u, timestep.v, timestep.ua, timestep.va,
                    np.asarray(nc.variables['siglev_center'][:]).T)
            if 'zeta' in variables:
                nc.variables['zeta'][0,:]       = timestep.zeta
                print('  - Updated zeta')

            if 'temp' in variables:
                nc.variables['temp'][0,:,:]     = timestep.temp
                print('  - Updated temp')

            if 'salt' in variables:
                nc.variables[ROMS_TO_FVCOM['salt']][0,:,:] = timestep.salt
                print('  - Updated salinity')

            if 'u' in variables:
                nc.variables['u'][0, :, :]      = timestep.u
                print('  - Updated u')

            if 'v' in variables:
                nc.variables['v'][0, :, :]      = timestep.v
                print('  - Updated v')

            if 'ua' in variables:
                nc.variables['ua'][0,:]         = timestep.ua
                print('  - Updated ua')

            if 'va' in variables:
                nc.variables['va'][0,:]         = timestep.va
                print('  - Updated va')

            if eta_tendency is not None:
                report = apply_initial_continuity(
                    nc, self.fvcom_grid, eta_tendency,
                    **(continuity_options or {}),
                )
                nc.setncattr('initial_continuity_source', 'ROMS')
                nc.setncattr(
                    'initial_continuity_parent_times_mjd',
                    ', '.join(f'{value:.12g}'
                              for value in self.continuity_parent_times),
                )
                print(
                    '  - Parent-driven continuity correction: '
                    f"RMS {report.attrs['rms_residual_before_m_s']:.3e} -> "
                    f"{report.attrs['rms_residual_after_m_s']:.3e} m/s"
                )
    def find_roms_to_start_from(self, verbose):
        '''
        Search for the relevant time and index over more than one file, in case we use a forecast- or a HI-NorKyst file
        '''
        with netCDF4.Dataset(self.restartfile) as nc:
            self._prepare_search()
            # The S3 lookback can extend beyond the start of the archive.
            # The exact restart timestamp still has to be present below.
            options = {'require_daily_coverage': False} if isinstance(self.ROMS, IMRHistoryS3) else {}
            times, paths, indices = rn.make_fileList(
                self.start_time, self.stop_time, self.ROMS, **options)
            target = float(nc['time'][0])

        self.source_times = np.asarray(times, dtype=np.float64)
        self.source_paths = list(paths)
        self.source_indices = np.asarray(indices, dtype=np.int64)
        matches = np.flatnonzero(self.source_times == target)
        if matches.size == 0:
            raise CouldNotFindRestartTime("We were not able to find a suitable restart time")

        self.restart_source_time = target
        self.path = self.source_paths[int(matches[0])]
        self.index_here = int(self.source_indices[int(matches[0])])
        self.indices = self.source_indices.tolist()

        if verbose:
            with open_roms_dataset(self.path, opener=netCDF4.Dataset) as nc:
                found_date = read_roms_datetimes(nc, self.index_here)
                print(f'    - Found data for {found_date}')

    def _prepare_search(self, days = 2):
        '''
        Search over a some days to make sure that you will find the correct restart file
        '''
        start = self.restart_time-timedelta(days = days)
        self.start_time = "{0.year}-{0.month:02}-{0.day:02}".format(start)
        self.stop_time  = "{0.year}-{0.month:02}-{0.day:02}".format(self.restart_time)

class CouldNotFindRestartTime(Exception): pass

def smooth_fields(restartfile, fields = ['ua', 'va', 'zeta', 'u', 'v'], n = 10):
    '''
    Smooth fields in the restartfile
    '''
    M = FVCOM_grid(restartfile)
    with netCDF4.Dataset(restartfile, 'r+') as restart:
        for field in fields:
            print(f'\n-{field=}')
            if len(restart[field].shape) == 2:
                restart[field][-1, :] = M.smooth(restart[field][-1, :], n = n)

            elif len(restart[field].shape) == 3:
                for s in range(restart.dimensions['siglay'].size):
                    restart[field][-1, s, :] = M.smooth(restart[field][-1, s, :], n = n)

            else:
                raise ValueError('what?')
