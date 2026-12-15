
import numpy as np
import mosaic as mosaic
from skimage.filters import threshold_multiotsu

import matplotlib.pyplot as plt


class ResolutionParameter:
    """Class to derive optimal resolution parameter for MoSAIC clustering.

    MoSAIC has to main purposes: 1) reduction of dimensionality and 2) finding
    features of similar motion by clustering them.
    However, the choice of gamma has typically two effects:
        - larger gamma: more but smaller clusters of high correlation
        - smaller gamma: fewer but larger clusters of small correlation
    Therefore, one has to balance the size of the clusters with the inter-cluster
    correlation which is a problem/system dependent choice.

    The recommended method is to do a 2D scan (threshold, n_features) with
    the 'highly_correlated_features' function and take the median of the output values.
    
    Parameters
    ----------
    input_features: np.array,
        Shape (K,M,N) with K trajectories, M rows and N columns.
        Input data with features as columns and rows as time steps.
    correlation_matrix: np.array, default = None,
        (N,N) Array with the correlation values between all features.

    Example
    -------
    >>  input_features = io.load_npArray(data_file)
    >>  resPara = rp.ResolutionParameter(input_features)
    >>  resPara.derive_corr_matrix()
    >>  thresholds = [0.5, 0.6, 0.7]
    >>  n_features = [3, 5, 7]
    >>  corr_feature = []
    >>  for t, n in itertools.product(thresholds, n_features):
    >>      corr_feature.append(
                resPara.highly_correlated_features(
                    corr_threshold=t,
                    n_features=n
                    )
                )
    >>  # Optimal value of the resolution parameter
    >>  print(np.nanmedian(corr_feature[:,1]))

    """
    def __init__(self,
                 input_features: np.array,
                 correlation_matrix: np.array = None,):
        self.input_features = input_features
        self.correlation_matrix = correlation_matrix

    def derive_corr_matrix(self, ):
        """Derive correlation matrix for input features
        """
        sim = mosaic.Similarity(metric='correlation')
        sim.fit(self.input_features)
        self.correlation_matrix = sim.matrix_
        np.fill_diagonal(self.correlation_matrix, -np.inf) # set self-correlation to -np.inf

    def simple_thresholding(self,
                            n_entries: int = 4,):
        """For each feature, take the [n_entries] highest correlation entries.
        Split into two classes: noise and cluster.
        Optimal resolution parameter is threshold value between them.

        Parameters
        ----------
        n_entries: int, number of highest correlation entries to consider for thresholding

        Return
        ------
        threshold: float, optimal resolution parameter for MoSAIC clustering
        """
        if self.correlation_matrix is None:
            self.derive_corr_matrix()
        sorted_indices = np.argsort(self.correlation_matrix, axis=1)
        top_indices = np.take(sorted_indices, np.arange(-n_entries, 0), axis=1)[:, ::-1]
        top_values = np.take_along_axis(self.correlation_matrix, top_indices, axis=1)
            
        thresholds = threshold_multiotsu(np.concatenate(top_values), classes=2)
        return thresholds[0]
    
