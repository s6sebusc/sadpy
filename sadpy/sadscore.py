import numpy as np
from sadpy.wv_transform import wv_analysis


def sad(forecast: wv_analysis, target: wv_analysis) -> dict:
    '''
    compare two transformed fields in terms of scale, anisotropy and direction
    example usage: 
        obs_analysis = dt_analysis(obs)
        for_analysis = dt_analysis(forecast)
        sad( obs_analysis, for_analysis )
    '''
    cen_f, cen_t = forecast.spectrum_center, target.spectrum_center
    scores = dict(
        scale = cen_f['scale'] - cen_t['scale'],
        anisotropy = cen_f['anisotropy'] - cen_t['anisotropy'],
        direction = diff_angles( cen_f['direction'], cen_t['direction'] ),
    )
    return scores

def spectrum_emd(forecast: wv_analysis, target: wv_analysis) -> np.array:
    '''
    Compare distribution of energy across scales terms of the earth mover's distance (emd). Does not differentiate between directions at the moment. 
    '''
    sf = forecast.normalised_spectrum.sum(axis=1)
    st = target.normalised_spectrum.sum(axis=1)
    # 1D emd looks just like CRPS, see Villani book
    emd = np.abs( np.cumsum(sf, axis=0) - np.cumsum(st, axis=0) ).mean(axis=0)
    return emd

def diff_angles( phi1: np.array, phi2:np.array ) -> np.array:
    ''' distance between two angles '''
    d = phi2 - phi1
    d = np.where( d > 90, d-180, d )
    d = np.where( d < -90, d+180, d )
    return d