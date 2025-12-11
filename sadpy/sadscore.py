import numpy as np
from sadpy.wv_transform import dt_analysis


def sad(forecast: dt_analysis, target: dt_analysis) -> dict:
    '''
    compare two transformed fields in terms of scale, anisotropy and direction
    example usage: 
        obs_analysis = dt_analysis(obs)
        for_analysis = dt_analysis(forecast)
        sad( obs_analysis, for_analysis )
    '''
    cen_f, cen_t = forecast.spectrum_center, target.spectrum_center
    dz = cen_f['scale'] - cen_t['scale']
    dr = cen_f['anisotropy'] - cen_t['anisotropy']
    dp = diff_angles( cen_f['direction'], cen_t['direction'] )
    return dict( scale=dz, anisotropy=dr, direction=dp )


def diff_angles( phi1, phi2 ):
    ''' distance between two angles '''
    d = phi2 - phi1
    if d > 90:
        d -= 180
    if d < -90:
        d += 180
    return d