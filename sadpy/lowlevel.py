import numpy as np
import json
from importlib import resources
from typing import Any

def decimate(x, axis=0, start=0):
    """select every second sample along some axis"""
    idx = np.arange(start, x.shape[axis], 2)
    return np.take(x, idx, axis=axis)


def axis_multiply(field, vector, axis=0):
    """multiply a multidimensional array by a vector along some dimension"""
    assert len(vector) == field.shape[axis], "dimension mismatch"
    new_shape = np.ones(field.ndim, dtype=int)
    new_shape[axis] = len(vector)
    return field * vector.reshape(new_shape)


def raw_to_complex(x):
    """
    combine the raw coefficients from the different trees into the six complex daughters
    """
    real_parts = np.stack(
        [
            x["lowpass_b_highpass_b"] - x["lowpass_a_highpass_a"],
            x["highpass_b_highpass_b"] + x["highpass_a_highpass_a"],
            x["highpass_b_lowpass_b"] - x["highpass_a_lowpass_a"],
            x["highpass_b_lowpass_b"] + x["highpass_a_lowpass_a"],
            x["highpass_b_highpass_b"] - x["highpass_a_highpass_a"],
            x["lowpass_b_highpass_b"] + x["lowpass_a_highpass_a"],
        ],
        axis=-1,
    )
    imag_parts = np.stack(
        [
            x["lowpass_b_highpass_a"] + x["lowpass_a_highpass_b"],
            x["highpass_b_highpass_a"] - x["highpass_a_highpass_b"],
            x["highpass_b_lowpass_a"] + x["highpass_a_lowpass_b"],
            x["highpass_b_lowpass_a"] - x["highpass_a_lowpass_b"],
            x["highpass_b_highpass_a"] + x["highpass_a_highpass_b"],
            x["lowpass_b_highpass_a"] - x["lowpass_a_highpass_b"],
        ],
        axis=-1,
    )
    return (real_parts + 1j * imag_parts) / np.sqrt(2)

def insert_holes(filter):
    return [0] + [value for coef in filter for value in (coef, 0)]


_BIASCOR_PATH = resources.files("sadpy.data").joinpath("A_b_bp.json")
with _BIASCOR_PATH.open("r", encoding="utf-8") as f:
    _BIASCOR_DATA = json.load(f)

def get_biascor_matrix(N: int):
    return np.array(_BIASCOR_DATA.get(f"N{N}", None))

# higher levels have two different filters, for level 1 this is achieved by different decimation
forward_filters = {
    "first_level": {
        "lowpass": [
            -0.0018,
            0,
            0.0223,
            -0.0469,
            -0.0482,
            0.2969,
            0.5555,
            0.2969,
            -0.0482,
            -0.0469,
            0.0223,
            0,
            -0.0018,
        ],
        "highpass": [
            -0.0001,
            0,
            0.0013,
            -0.0019,
            -0.0072,
            0.0239,
            0.0556,
            -0.0517,
            -0.2998,
            0.5594,
            -0.2998,
            -0.0517,
            0.0556,
            0.0239,
            -0.0072,
            -0.0019,
            0.0013,
            0,
            -0.0001,
        ],
        "highpass2": [
            -0.0004,
            -0.0006,
            -0.0001,
            0.0042,
            0.0082,
            -0.0074,
            -0.0615,
            -0.1482,
            -0.1171,
            0.6529,
            -0.1171,
            -0.1482,
            -0.0615,
            -0.0074,
            0.0082,
            0.0042,
            -0.0001,
            -0.0006,
            -0.0004,
        ],
    },
    "higher_levels": {
        "b": {
            "lowpass": [
                0.0033,
                -0.0039,
                0.0347,
                -0.0389,
                -0.1172,
                0.2753,
                0.7561,
                0.5688,
                0.0119,
                -0.1067,
                0.0238,
                0.017,
                -0.0054,
                -0.0046,
            ],
            "highpass": [
                -0.0046,
                0.0054,
                0.017,
                -0.0238,
                -0.1067,
                -0.0119,
                0.5688,
                -0.7561,
                0.2753,
                0.1172,
                -0.0389,
                -0.0347,
                -0.0039,
                -0.0033,
            ],
            "highpass2": [
                -0,
                -0.0096,
                -0.0255,
                -0.0264,
                -0.0076,
                0.2627,
                0.4368,
                -0.8381,
                -0.0448,
                0.1732,
                0.0614,
                0.021,
                -0.0004,
                -0.0028,
            ],
        },
        "a": {
            "lowpass": [
                -0.0046,
                -0.0054,
                0.017,
                0.0238,
                -0.1067,
                0.0119,
                0.5688,
                0.7561,
                0.2753,
                -0.1172,
                -0.0389,
                0.0347,
                -0.0039,
                0.0033,
            ],
            "highpass": [
                -0.0033,
                -0.0039,
                -0.0347,
                -0.0389,
                0.1172,
                0.2753,
                -0.7561,
                0.5688,
                -0.0119,
                -0.1067,
                -0.0238,
                0.017,
                0.0054,
                -0.0046,
            ],
            "highpass2": [
                -0.0028,
                -0.0004,
                0.021,
                0.0614,
                0.1732,
                -0.0448,
                -0.8381,
                0.4368,
                0.2627,
                -0.0076,
                -0.0264,
                -0.0255,
                -0.0096,
                -0,
            ],
        },
    },
}
