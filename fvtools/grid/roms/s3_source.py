"""File discovery and seekable NetCDF4 reads for HI's S3 history archive."""

from contextlib import ExitStack
from datetime import datetime
from pathlib import PurePosixPath
import re

from s3fs import S3FileSystem
import xarray as xr


HI_S3_ENDPOINT = 'https://s3.hi.no'
_HISTORY_INTERVAL = re.compile(r'(?P<start>[0-9]{10})-(?P<stop>[0-9]{10})')


def _filesystem():
    # Use the standard AWS credential chain, including AWS_PROFILE. HI uses
    # a custom S3 endpoint with the bucket name in the URL path.
    return S3FileSystem(endpoint_url=HI_S3_ENDPOINT,
                        config_kwargs={'s3': {'addressing_style': 'path'}})


def history_objects(folder, filename_prefix):
    """Yield (first hour, last hour, S3 URL) for one product and year."""
    try:
        objects = _filesystem().ls(folder, detail=True)
    except FileNotFoundError:
        # The archive may start in the requested year, with no preceding folder.
        return

    for entry in objects:
        if entry['type'] != 'file':
            continue
        key = entry['name']
        name = PurePosixPath(key).name
        if not name.startswith(filename_prefix):
            continue
        match = _HISTORY_INTERVAL.fullmatch(name.removeprefix(filename_prefix))
        if match:
            first = datetime.strptime(match['start'], '%Y%m%d%H')
            last = datetime.strptime(match['stop'], '%Y%m%d%H')
            if last < first:
                raise ValueError(f'Reversed ROMS history interval in s3://{key}')
            yield first, last, f's3://{key}'


class S3Dataset:
    """An xarray dataset with ownership of its underlying S3 file handle."""

    def __init__(self, path):
        with ExitStack() as resources:
            # HDF5 seeks between metadata and compressed chunks. A small block
            # cache avoids fetching 50 MiB up front for a narrow ROMS crop.
            remote = resources.enter_context(_filesystem().open(
                path, 'rb', block_size=1024**2, cache_type='blockcache',
                cache_options={'maxblocks': 32}))
            # Existing ROMS callers interpret numeric CF time themselves and
            # slice fields by position. Keep both time and indexing lazy.
            dataset = resources.enter_context(xr.open_dataset(
                remote, engine='h5netcdf', decode_times=False,
                create_default_indexes=False, cache=False))
            self._dataset = dataset
            self._resources = resources.pop_all()

    @property
    def variables(self):
        # Use DataArrays so CF attributes such as units are available in the
        # same way as in netCDF4.Variable.
        return self._dataset

    def __getitem__(self, name):
        return self._dataset[name]

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()

    def close(self):
        # The HDF5 handle must close before the file object it reads from.
        self._resources.close()
