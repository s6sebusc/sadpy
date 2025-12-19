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

def scalewise_error(forecast: wv_analysis, target: wv_analysis, p=2) -> np.array:
    '''
    |forecast - target|**p, separated by scale, summed up over space and direction. 
    Can be used to compute ISS. 
    '''
    c_f, c_t = forecast.wv_coefficients, target.wv_coefficients
    error = [ (np.absolute(x-y)**p).sum(axis=(0,1,2)) for x,y in zip(c_f, c_t) ]
    return np.array(error)

def sad_phase(forecast: wv_analysis, target: wv_analysis) -> np.array:
    '''
    scale-wise phase displacement
    '''
    phase_diffs = []
    for c_f, c_t in zip( forecast.wv_coefficients, target.wv_coefficients ):
        # transpose so extra dimensions in either field land at the start and can broadcast
        delta_phi = np.abs( np.angle(c_t).T - np.angle(c_f).T ).T/np.pi
        delta_phi = np.minimum( delta_phi, 2-delta_phi )
        weights   = (np.absolute(c_t.T)**2 + np.absolute(c_f.T)**2).T
        phase_diffs.append( np.average(delta_phi, axis=(0,1,2), weights=weights) )
    return np.array(phase_diffs)


def subtract_coefs(x,y):
    ''' helper function to subtract fields which may have extra dimensions at the end '''
    return (x.T - y.T).T

def add_coefs(x,y):
    return (x.T + y.T).T