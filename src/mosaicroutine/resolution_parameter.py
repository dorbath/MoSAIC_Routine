
import numpy as np
import mosaic as mosaic
from skimage.filters import threshold_multiotsu
import mosaicroutine.utils as utils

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
                            n_entries: int = None,):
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
        if n_entries is None:
            n_entries = np.shape(self.correlation_matrix)[0] // 10

        sorted_indices = np.argsort(self.correlation_matrix, axis=1)
        top_indices = np.take(sorted_indices, np.arange(-n_entries, 0), axis=1)[:, ::-1]
        top_values = np.take_along_axis(self.correlation_matrix, top_indices, axis=1)
            
        thresholds = threshold_multiotsu(np.concatenate(top_values), classes=2)
        return thresholds[0]

    def scan_resolution(self,
                        min_gamma,
                        max_gamma,
                        step=0.05,
                        n_repeats=5,
                        corr_metric='correlation',
                        max_clusters=10,
                        output_path=None):
        """Scan the resolution parameter and record the clustering stability.

        For every gamma value the MoSAIC clustering is repeated `n_repeats`
        times. The scores are summarised (mean/std) and the clustering closest
        to the median score is kept as the representative run for the Sankey
        flow plot.

        Parameters
        ----------
        min_gamma, max_gamma: float,
            Range of the resolution parameter.
        step: float, default=0.05,
            Spacing of the gamma grid.
        n_repeats: int, default=5,
            Number of repeated clusterings per gamma value.
        corr_metric: str, default='correlation',
            Correlation metric to use for MoSAIC clustering
            ("correlation", "NMI", "GY", "JSD")
        max_clusters: int, default=10,
            Clusters beyond this index are merged into the noise cluster
            for the Sankey plot.
        output_path: str, optional,
            If given, the scan figure and the Sankey figure are saved there.

        Return
        ------
        thresholds: np.array, scanned gamma values
        scores: np.array, shape (n_thresholds, n_repeats), MoSAIC scores
        clusterings: list, representative clustering per gamma (Sankey input)
        """
        thresholds = np.round(np.arange(min_gamma, max_gamma + step / 2, step), 2)
        features = self.input_features.reshape(-1, self.input_features.shape[-1])
        scores, clusterings = [], []

        for gamma in thresholds:
            partitions, run_scores = [], []
            for _ in range(n_repeats):
                _, clusters, score = utils.perform_MoSAIC_clustering(
                    features,
                    resolution_parameter=gamma,
                    corr_metric=corr_metric
                )
                partitions.append(clusters)
                run_scores.append(score)

            scores.append(run_scores)
            # keep the run closest to the median score as representative
            best = np.argmin(np.abs(np.array(run_scores) - np.median(run_scores)))
            clusterings.append(
                utils.preprocess_sankey_list(
                    [partitions[best]], max_clusters=max_clusters)[0]
            )

            print(f'gamma={gamma:.2f}: {np.round(run_scores, 3)} | '
                  f'mean={np.mean(run_scores):.3f} '
                  f'std={np.std(run_scores):.3f}')

        scores = np.array(scores)

        if output_path is not None:
            utils.plot_resolution_scan(thresholds, scores, output_path)
            utils.plot_sankey_flow(
                clusterings,
                sankey_labels=[fr'$\gamma={t}$' for t in thresholds]
            )
            utils.savefig(f'{output_path}/Sankey_ClusteringScan.pdf')
            print(utils.sankey_scores(clusterings, noise_label=' ',
                                      labels=[f'{t}' for t in thresholds]))

        return thresholds, scores, clusterings
    
