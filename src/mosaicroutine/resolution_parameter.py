from turtle import position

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
    
    def highly_correlated_features(
            self,
            corr_threshold: float = 0.5,
            n_features: int = 3,
            bins: int = 50):
        """Isolate features that are highly correlated with several other features.
        Reduce the correaltion matrix to only these features and derive thresholds
        for each feature to separate high and low correlated features.
        
        Parameters
        ----------
        corr_threshold: float, minimum correlation requires (default: 0.5)
        n_features: int, number of features with minimum corrleation (default: 3)
        bins: int, binning in histogram for thresholding and maximum derivations (default: 50) 
        
        Return
        ------
        position_max_hist: float,
            Value of the most often used threshold to split high and low correlated regions.
            (It selects the smallest possible entry if multiple are of same height)
        median_threshold: float,
            Median of all threshold values.
        """
        if self.correlation_matrix is None:
            self.derive_corr_matrix()

        # Obtain features with at least n_features that are correlated above 0.5
        high_corr_entries = self.correlation_matrix > corr_threshold
        n_high_corr_features = np.sum(high_corr_entries, axis=0)
        feature_mask = n_high_corr_features >= n_features
        # Filter correlation matrix for the highly correlated features
        filtered_correlation = self.correlation_matrix[np.ix_(feature_mask, feature_mask)]

        # Split each highly correlated feature into three classes
        feature_thresholds = []
        for i in range(filtered_correlation.shape[1]):
            feature_values = filtered_correlation[:, i]
            feature_values = feature_values[feature_values >= 0] # remove diagnonal entry
            hist = plt.hist(feature_values, bins=bins, range=(0, 1))
            if np.count_nonzero(hist[0].astype(int)) > 2:
                # Take highest of the three separation barriers as best one
                threshold = threshold_multiotsu(feature_values, classes=3, hist=hist[:2])[-1]
            else:
                threshold = np.nan
            plt.close()
            feature_thresholds.append(threshold)

        hist = plt.hist(feature_thresholds, bins=bins, range=(0, 1))
        plt.close()
        # find bin with largest entry (smallest/first one is taken)
        if np.count_nonzero(hist[0].astype(int)) != 0:
            max_hist = np.nanargmax(hist[0])
            position_max_hist = (hist[1][max_hist]+hist[1][max_hist+1])/2
        else:
            position_max_hist = np.nan
        median_threshold = np.nanmedian(feature_thresholds)

        return position_max_hist, median_threshold
