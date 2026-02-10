import numpy as np

from sadpy import sad, wv_analysis


def test_sad():
    n = 3
    n_samples = 5
    empty = np.zeros((n_samples, 2**n, 2**n))
    analysis = wv_analysis(empty)
    sadscores = sad(analysis, analysis)
    expected = dict(
        scale=np.zeros(n_samples),
        anisotropy=np.zeros(n_samples),
        direction=np.zeros(n_samples),
    )
    assert sadscores.keys() == expected.keys()
    for x, y in zip(sadscores.values(), expected.values(), strict=True):
        assert np.array_equal(x, y)
