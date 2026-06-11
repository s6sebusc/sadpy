import warnings
from collections.abc import Callable
from copy import deepcopy
from typing import Self

import numpy as np
from scipy.ndimage import convolve1d
from scipy.signal import fftconvolve, oaconvolve

from sadpy.lowlevel import axis_multiply, decimate, forward_filters, raw_to_complex, insert_holes, get_biascor_matrix

def fftconvolve1d(input, weights, axis=-1, output=None, mode='reflect'):
    # shifted by 1 element compared to the usual convolve1d if the filter has even number of samples ... 
    new_shape = np.ones(input.ndim, dtype=int)
    new_shape[axis] = len(weights)
    return fftconvolve(input, np.array(weights).reshape(new_shape), mode="same", axes=axis)


def oaconvolve1d(input, weights, axis=-1, output=None, mode='reflect'):
    new_shape = np.ones(input.ndim, dtype=int)
    new_shape[axis] = len(weights)
    return oaconvolve(input, np.array(weights).reshape(new_shape), mode="same", axes=axis)

def dtcwt(
    x: np.array,
    n_levels: int = 6,
    boundary_method: str = "wrap",
    filters=forward_filters["higher_levels"],
    return_raw=False,
    decimated: bool = True, 
    convolution = convolve1d
):
    """
    only the forward dtcwt with the special filters for the high/high daughters.
    """
    raw_coefficients = [dtcwt_level1(x, boundary_method, decimated)]
    filters = deepcopy(filters)
    # loop over all combinations of high and low pass a and b for rows and columns
    for j in range(1, n_levels):
        if not decimated:
            for fgroup in filters.values():
                for f in fgroup.values():
                    f[:] = insert_holes(f)
        raw_coefficients.append({})
        for row_filters in ("a", "b"):
            for col_filters in ("a", "b"):
                lowpass = raw_coefficients[j - 1][
                    f"lowpass_{row_filters}_lowpass_{col_filters}"
                ]
                for row_operation in ("lowpass", "highpass"):
                    for col_operation in ("lowpass", "highpass"):
                        if row_operation == "highpass" and col_operation == "highpass":
                            # special filters for the double highpass case
                            filter1 = filters[row_filters]["highpass2"]
                            filter2 = filters[col_filters]["highpass2"]
                        else:
                            filter1 = filters[row_filters][row_operation]
                            filter2 = filters[col_filters][col_operation]
                        coefficients = convolution(
                            lowpass, filter1, axis=-2, mode=boundary_method
                        )
                        if decimated:
                            coefficients = decimate(coefficients, axis=-2)
                        coefficients = convolution(
                            coefficients, filter2, axis=-1, mode=boundary_method
                        )
                        if decimated:
                            coefficients = decimate(coefficients, axis=-1)
                        filtername = f"{row_operation}_{row_filters}_{col_operation}_{col_filters}"
                        raw_coefficients[j][filtername] = coefficients
    if not return_raw:
        res = [raw_to_complex(x) for x in raw_coefficients]
        # level 1 needs to be re-ordered, haven't found the clean solution yet
        res[0] = res[0][..., [5, 1, 3, 2, 4, 0]]
    else:
        res = raw_coefficients
    return res


def dtcwt_level1(x: np.array, boundary_method: str = "wrap", decimated: bool = True, convolution = convolve1d):
    """
    In the first level, the a and b filters are realsied by only two convolutions
    with a special set of filters followed by selection of the even or odd samples.
    """
    filter_family = forward_filters["first_level"]
    raw_coefficients = {}
    row_coefficients = {
        operation: convolution(x, filter_coefs, axis=-2, mode=boundary_method)
        for operation, filter_coefs in filter_family.items()
    }

    for i, row_filters in enumerate(["a", "b"]):
        for row_operation in ("lowpass", "highpass"):
            for col_operation in ("lowpass", "highpass"):
                if row_operation == "highpass" and col_operation == "highpass":
                    o1 = "highpass2"
                    o2 = "highpass2"
                else:
                    o1 = row_operation
                    o2 = col_operation
                if decimated:
                    coefficients = decimate(row_coefficients[o1], start=i, axis=-2)
                else:
                    coefficients = np.roll(row_coefficients[o1], shift=-i, axis=-2)
                coefficients = convolution(
                    coefficients, filter_family[o2], axis=-1, mode=boundary_method
                )
                for j, col_filters in enumerate(["a", "b"]):
                    filtername = (
                        f"{row_operation}_{row_filters}_{col_operation}_{col_filters}"
                    )
                    if decimated:
                        raw_coefficients[filtername] = decimate(coefficients, start=j, axis=-1)
                    else:
                        # TODO probably need to shift here instead
                        raw_coefficients[filtername] = np.roll(coefficients, shift=-j, axis=-1)
    return raw_coefficients


class wv_analysis:
    """
    class to handle boundary conditions, transform, wavelet spectrum and the
    spectrum's center of mass, as used by the sad scores.
    """

    def __init__(
        self,
        fields: np.array,
        n_levels: int | None = None,
        Nx: int | None = None,
        Ny: int | None = None,
        boundary_mode: str = "constant",
        wv_transform: Callable = dtcwt,
        verbose: bool = True,
        **wv_kwargs,
    ):
        """
        Initialise the wavelet analysis of one or more fields.

        Parameters
        ----------
        fields:
            2 or more dimensional array, wavelets are applied along the first two axes
        n_levels:
            number of scales to include, can at most be floor(log2(max(Nx, Ny)))
        Nx, Ny:
            x and y sizes to which the fields are extended
        boundary_mode:
            method by which the fields are extended, passed as mode to np.pad
        wv_transform:
            function to perform the wavelet transform, must behave like dtcwt
        verbose:
            toggle messages from the wavelet processing (at the moment only one)
        **wv_kwargs:
            optional arguments passed to the wv_transform function

        """
        self.wv_transform = wv_transform
        self.boundary_mode = boundary_mode
        self.decimated = wv_kwargs.get("decimated", True)
        self.wv_kwargs = wv_kwargs
        self.verbose = verbose
        self._wv_coefficients = None
        self._spectrum = None

        self.Nx, self.Ny = Nx, Ny
        if self.Nx is None:
            self.Nx = fields.shape[-2]
        else:
            fields = self.expand(fields, size=self.Nx, axis=-2, mode=self.boundary_mode)
        if self.Ny is None:
            self.Ny = fields.shape[-1]
        else:
            fields = self.expand(fields, size=self.Ny, axis=-1, mode=self.boundary_mode)
        if self.Nx % 2:
            warnings.warn("Nx was odd, removing the first index", stacklevel=2)
            fields = fields[..., 1:, :]
            self.Nx -= 1
        if self.Ny % 2:
            warnings.warn("Ny was odd, removing the first index", stacklevel=2)
            fields = fields[..., :, 1:]
            self.Ny -= 1
        assert (fields.shape[-2] == self.Nx) & (fields.shape[-1] == self.Ny)
        self.fields = fields

        Jmax = int(np.floor(np.log2(min(self.Nx, self.Ny))))
        if n_levels is None:
            self.n_levels = Jmax
        else:
            if n_levels > Jmax:
                raise ValueError(f"largest possible scale is {Jmax}")
            self.n_levels = n_levels
        assert self.n_levels > 0

    @property
    def wv_coefficients(self) -> list[np.ndarray]:
        """the direct output of the forward transform"""
        if self._wv_coefficients is None:
            if self.verbose:
                print("computing the wavelet transform")
            self._wv_coefficients = self.wv_transform(
                self.fields, n_levels=self.n_levels, **self.wv_kwargs
            )
        return self._wv_coefficients

    @wv_coefficients.setter
    def wv_coefficients(self, coefficients):
        self._wv_coefficients = coefficients

    @property
    def spectrum(self) -> np.ndarray:
        """mean squared wavelet coefficients, summed up over the fields"""
        if self._spectrum is None:
            if self.decimated:
                self._spectrum = np.stack(
                    [
                        np.sum(np.absolute(x) ** 2, axis=(-3, -2))
                        for x in self.wv_coefficients
                    ],
                    axis=-1,
                )
            else:
                self._spectrum = np.stack(
                    [
                        np.absolute(x)**2 
                        for x in self.wv_coefficients
                    ],
                    axis=-1,
                )
                self._spectrum = self.apply_biascor(self._spectrum)
                #self._spectrum = np.clip(self._spectrum, 0, None)
        return self._spectrum

    @spectrum.setter
    def spectrum(self, spectrum):
        self._spectrum = spectrum

    @property
    def normalised_spectrum(self) -> np.ndarray:
        """spectrum normalised to sum 1."""
        spec = self.spectrum
        #assert np.all(spec[np.isfinite(spec)] >= 0)
        norm = spec.sum(axis=(-2, -1), keepdims=True)
        norm = np.where(norm == 0, 1, norm)
        return spec / norm

    @property
    def spectrum_center(self) -> dict:
        """
        summary of the spectrum in terms of the central coordinates:
        central scale, anisotropy and direction. Latter two are only computed
        if there are six directions (from the dtcwt)
        """
        sp = self.normalised_spectrum
        scales = np.arange(1, sp.shape[-1] + 1)
        center = dict(scale=np.sum(axis_multiply(sp, scales, axis=-1), axis=(-2, -1)))
        if sp.shape[-2] == 6:
            angles = np.deg2rad(np.arange(0, 360, 60))
            pos_x = np.sum(axis_multiply(sp, np.cos(angles), axis=-2), axis=(-2, -1))
            pos_y = np.sum(axis_multiply(sp, np.sin(angles), axis=-2), axis=(-2, -1))
            phi = (np.rad2deg(np.arctan2(pos_y, pos_x))) / 2 + 15
            phi = np.where(phi < 0, phi + 180, phi)
            center["anisotropy"] = np.sqrt(pos_x**2 + pos_y**2)
            center["direction"] = phi
        return center

    def mean(self, axis=0, keepdims=False) -> Self:
        """Average the spectrum over some of its dimensions"""
        averaged_analysis = deepcopy(self)
        averaged_analysis.spectrum = self.spectrum.mean(axis=axis, keepdims=keepdims)
        return averaged_analysis

    def expand(self, fields: np.ndarray, size: int, axis: int, mode: str) -> np.ndarray:
        """
        Expand the fields to a desired size along some axis.
        """
        shp = fields.shape
        p_start = int(np.floor((size - shp[axis]) / 2))
        if p_start < 0:
            raise ValueError("Nx or Ny was smaller than the image dimension")
        p_end = size - shp[axis] - p_start
        pad_width = [(0, 0)] * fields.ndim
        pad_width[axis] = (p_start, p_end)
        return np.pad(fields, tuple(pad_width), mode=mode)

    def apply_biascor(self, spectrum):
        A = get_biascor_matrix(self.Nx)
        spec_flat = spectrum.reshape(*spectrum.shape[:-2], -1, order="C")
        res_flat = spec_flat @ A
        return res_flat.reshape(*spectrum.shape, order="C")