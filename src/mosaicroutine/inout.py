import numpy as np
from genericpath import isfile
import glob


def load_npArray(file_name: str, dtype=np.float32) -> np.array:
    """Load a np.array from 'file_name'
    or multiple files matching 'file_name*'

    Parameters
    ----------
    file_name: str,
        path and prefix of file(s)
    dtype: np.DataType,default=np.float32

    Return
    ------
    loaded array as np.array of ndim=3
        dim 1: trajectories
        dim 2: samples/frames
        dim 3: features
    """
    # Save string of input files to load
    input_files = []
    if isfile(file_name):
        input_files = [file_name]
    else:
        input_files = glob.glob(file_name + '*')
        if not input_files:
            raise FileNotFoundError(
                f"File {file_name} does not exist and no files matching {file_name}* are found. "
            )
    # Load input files
    loaded_arrays = []
    for f in input_files:
        print(f'Loading: {f}')
        loaded_arrays.append(np.loadtxt(f, dtype=dtype))

    # Stack the files to a 3D shape (n_files, n_frames, n_features)
    try:
        return np.stack(loaded_arrays, axis=0)
    except ValueError as e:
        raise ValueError(
            f"Error while stacking loaded arrays. Ensure all files have the same shape. {e}"
        )
