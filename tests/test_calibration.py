import numpy as np

from autocall import HestonParams
from autocall.calibration import calibrate_heston, synthetic_surface

TRUE = HestonParams(v0=0.035, kappa=1.8, theta=0.055, sigma=0.7, rho=-0.75)


def test_recovers_parameters_from_clean_surface():
    res = calibrate_heston(synthetic_surface(TRUE))
    assert res.rmse_vol < 1e-4
    assert np.allclose(res.params.as_array(), TRUE.as_array(), rtol=0.05, atol=0.01)


def test_noisy_surface_fits_to_noise_level():
    res = calibrate_heston(synthetic_surface(TRUE, noise_vol=0.002, seed=4))
    assert res.rmse_vol < 0.003
