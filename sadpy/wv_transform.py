import numpy as np
from scipy.ndimage import convolve1d
from sadpy.lowlevel import decimate, raw_to_complex, forward_filters, axis_multiply

class dt_analysis:
    '''
    class to handle boundary conditions, transform, and summary of 
    the dtcwt spectrum. 
    '''
    def __init__(self, field, n_levels=None, boundary_mode='constant', verbose=True):
        self.boundary_mode = boundary_mode
        self.verbose = verbose
        self.nx, self.ny = field.shape[0], field.shape[1]
        self.Jx, self.Jy = [ int(np.ceil(np.log2(x))) for x in (self.nx, self.ny) ]
        Jmin = min(self.Jx, self.Jy)
        # expand the input to the next bigger powers of 2 if necessary
        if self.nx < 2**self.Jx:
            field = self.expand(field, size=2**self.Jx, axis=0, mode=self.boundary_mode)
        if self.ny < 2**self.Jy:
            field = self.expand(field, size=2**self.Jy, axis=1, mode=self.boundary_mode)  
        if n_levels is None:
            self.n_levels = Jmin
        else:
            assert n_levels > 0
            if n_levels > Jmin:
                raise ValueError(f'largest possible scale is {Jmin}')
            self.n_levels = n_levels    
        self.field = field
        self._complex_coefficients = None
        self._spectrum = None

    @property
    def complex_coefficients(self) -> list[np.ndarray]:
        ''' the direct output of the forward transform '''
        if self._complex_coefficients is None:
            if self.verbose:
                print('computing the dtcwt')
            self._complex_coefficients = dtcwt(self.field, n_levels=self.n_levels)
        return self._complex_coefficients

    @property
    def spectrum(self) -> np.ndarray:
        ''' mean squared complex coefficients, summed up over the field '''
        if self._spectrum is None:
            self._spectrum = np.array( [ np.sum(np.absolute(x)**2, axis=(1,2)) 
                                         for x in self.complex_coefficients ] )
        return self._spectrum

    @property
    def normalised_spectrum(self) -> np.ndarray:
        '''spectrum normalised to sum 1.'''
        assert np.min(self.spectrum) >= 0 
        return self.spectrum / self.spectrum.sum(axis=(0,1))

    @property
    def spectrum_center(self) -> dict:
        '''
        summary of the spectrum in terms of the central coordinates:
        central scale, anisotropy and direction
        '''
        sp = self.normalised_spectrum
        assert sp.shape[1] == 6
        angles = np.deg2rad(np.arange(0,360,60))
        scales = np.arange(1,sp.shape[0]+1)[:,None]
        pos_x = np.sum( axis_multiply( sp, np.cos(angles), axis=1 ), axis=(0,1) ) 
        pos_y = np.sum( axis_multiply( sp, np.sin(angles), axis=1 ), axis=(0,1) ) 
        pos_z = np.sum( axis_multiply( sp, scales, axis=0 ), axis=(0,1) )
        rho = np.sqrt( pos_x**2 + pos_y**2 )    
        phi = ( np.arctan2( pos_y,pos_x )*180/np.pi )/2 + 15
        phi = np.where( phi < 0, phi+180, phi )
        return dict(scale=pos_z, anisotropy=rho, direction=phi)
                
    def expand(self, field, size, axis, mode) -> np.ndarray:
        shp = field.shape
        p_start = int(np.floor( (size - shp[axis])/2 ))
        p_end   = size - shp[axis] - p_start
        pad_width = tuple( (  (p_start,p_end) if i==axis else (0,0) for i in range(len(shp)) ) )
        return np.pad( field, pad_width, mode=mode )

    
def dtcwt(x, n_levels=6, boundary_method='wrap'):
    '''
    only the forward dtcwt with the special filters for the high/high daughters.
    could also take a dict of filters as input I guess, but I only ever used these here. 
    '''
    filter_family = forward_filters['higher_levels']
    raw_coefficients = [ dtcwt_level1(x, boundary_method) ]
    # loop over all combinations of high and low pass a and b for rows and columns
    for j in range(1,n_levels):
        raw_coefficients.append({})
        for row_filters in ('a','b'):
            for col_filters in ('a','b'):    
                lowpass = raw_coefficients[j-1][f'lowpass_{row_filters}_lowpass_{col_filters}']
                for row_operation in ('lowpass', 'highpass'):
                    for col_operation in ('lowpass', 'highpass'):
                        if row_operation == 'highpass' and col_operation == 'highpass':
                            # special filters for the double highpass case
                            filter1 = filter_family[row_filters]['highpass2']
                            filter2 = filter_family[col_filters]['highpass2']
                        else:
                            filter1 = filter_family[row_filters][row_operation]
                            filter2 = filter_family[col_filters][col_operation]
                        coefficients = convolve1d(lowpass, filter1, axis=0, mode=boundary_method)
                        coefficients = decimate(coefficients, axis=0)
                        coefficients = convolve1d(coefficients, filter2, axis=1, mode=boundary_method)
                        coefficients = decimate(coefficients, axis=1)
                        filtername = f'{row_operation}_{row_filters}_{col_operation}_{col_filters}'
                        raw_coefficients[j][filtername] = coefficients
    
    complex_coefficients = [ raw_to_complex(x) for x in raw_coefficients ]
    return complex_coefficients


def dtcwt_level1(x, boundary_method='wrap'):
    '''
    In the first level, the a and b filters are realsied by only two convolutions
    with a special set of filters followed by selection of the even or odd samples. 
    '''
    filter_family = forward_filters['first_level']
    raw_coefficients = {}
    row_coefficients = {operation: convolve1d(x, filter_coefs, axis=0, mode=boundary_method)
                       for operation, filter_coefs in filter_family.items()}
    
    for i, row_filters in enumerate(['a','b']):
        for row_operation in ('lowpass', 'highpass'):
            for col_operation in ('lowpass', 'highpass'):
                if row_operation == 'highpass' and col_operation == 'highpass':
                    o1 = 'highpass2'
                    o2 = 'highpass2'
                else:
                    o1 = row_operation
                    o2 = col_operation
                coefficients = decimate( row_coefficients[o1], start=i, axis=0 )
                coefficients = convolve1d(coefficients,  filter_family[o2], axis=1, mode=boundary_method)
                for j, col_filters in enumerate(['a','b']):
                    filtername = f'{row_operation}_{row_filters}_{col_operation}_{col_filters}'
                    raw_coefficients[filtername] = decimate( coefficients, start=j, axis=1 )
    return raw_coefficients
