import numpy as np
import pytest

from sadpy import dtcwt, wv_analysis


def test_empty_dtcwt():
    n = 3
    n_samples = 5
    empty = np.zeros((n_samples, 2**n, 2**n))
    empty_transform = dtcwt(empty, n_levels=n)
    assert len(empty_transform) == 3
    for i, x in enumerate(empty_transform):
        expected = (n_samples, 2 ** (n - i - 1), 2 ** (n - i - 1), 6)
        assert x.shape == expected
        assert (x == 0 + 0j).all()


def test_empty_wv_analysis():
    Nx, Ny = 13, 8
    n_samples = 5
    empty = np.zeros((n_samples, Nx, Ny))
    with pytest.warns(UserWarning):
        analysis = wv_analysis(empty)
        assert analysis.Nx == Nx - 1
        assert analysis.Ny == Ny
        assert analysis.n_levels == 3
        assert analysis.spectrum.shape == (n_samples, 6, 3)
        assert (analysis.spectrum == 0).all()
        assert analysis.normalised_spectrum.shape == (n_samples, 6, 3)
        assert (analysis.normalised_spectrum == 0).all()
        mean_analysis = analysis.mean(axis=1)
        assert mean_analysis.normalised_spectrum.shape == (n_samples, 3)
        expected_center = dict(
            scale=np.zeros(n_samples),
            anisotropy=np.zeros(n_samples),
            direction=np.zeros(n_samples) + 15.0,
        )
        assert expected_center.keys() == analysis.spectrum_center.keys()
        for key, value in expected_center.items():
            assert np.array_equal(analysis.spectrum_center[key], value)
