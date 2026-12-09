import numpy as np
import pytest

from fvtools.grid.roms_grid import compute_roms_s_coordinates


def test_souza_vstretching_matches_roms_40_level_reference():
    # Reference rho coordinates from a 40-level ROMS file (Vstretching=5).
    s_rho, s_w = compute_roms_s_coordinates(40, 5)
    np.testing.assert_allclose(
        s_rho[:4], [-0.97990385, -0.94028846, -0.90144231, -0.86336538],
        atol=5e-9, rtol=0,
    )
    np.testing.assert_allclose(s_rho[-1], -0.004903846153846154, atol=1e-14)
    np.testing.assert_allclose(s_w[[0, 1, -2, -1]], [-1, -.96, -.01, 0])


@pytest.mark.parametrize('version', [1, 2, 3, 4])
def test_uniform_roms_s_coordinates(version):
    s_rho, s_w = compute_roms_s_coordinates(4, version)
    np.testing.assert_allclose(s_rho, [-.875, -.625, -.375, -.125])
    np.testing.assert_allclose(s_w, [-1, -.75, -.5, -.25, 0])


@pytest.mark.parametrize('version', [4.5, 6])
def test_unknown_stretching_is_rejected(version):
    with pytest.raises(ValueError, match='Unsupported ROMS Vstretching'):
        compute_roms_s_coordinates(4, version)
