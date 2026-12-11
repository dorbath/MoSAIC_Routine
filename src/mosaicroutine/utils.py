import numpy as np
import mosaic as mosaic
import matplotlib.pyplot as plt
import prettypyplot as pplt
import pandas as pd

from pysankey.sankey import sankey # https://pypi.org/project/pysankeybeta/
from scipy.optimize import linear_sum_assignment
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score


def perform_MoSAIC_clustering(input_features, resolution_parameter=0.5):
    """Perform MoSAIC clustering on input features
    
    Parameters
    ----------
    input_features: np.array,
        shape (n_samples, n_features),
        input features for clustering
    resolution_parameter: float, default=0.5,
        Controls minimal internal correlation of clusters
    
    Returns
    -------
    correlation_matrix: np.array,
        shape (n_features, n_features),
        derived correlation matrix (not yet ordered by clusters)
    clusters_sorted: list of lists,
        sorted clusters from largest to smallest
    """

    sim = mosaic.Similarity(metric='correlation')
    sim.fit(input_features)
    correlation_matrix = sim.matrix_
    clustering = mosaic.Clustering(
        mode='CPM',
        weighted=True,
        resolution_parameter=resolution_parameter,)
    clustering.fit(correlation_matrix)

    # Get cluster idx for each coords position and sort from largest to smallest cluster
    idxs = np.argsort([len(cluster) for cluster in clustering.clusters_], )[::-1]
    clusters_sorted = clustering.clusters_[idxs]

    return correlation_matrix, clusters_sorted

####################
## Plotting utils ##
####################

def savefig(path: str) -> None:
    """Save generated plot in 'path' and print out 'path' for easier access"""
    pplt.savefig(path, bbox_inches='tight')
    print(path)
    plt.close()

def plot_sankey_flow(sankey_list, output_path=''):
    """Plot Sankey/flow diagrams between consecutive MoSAIC iterations.

    Shows how cluster assignments change from one MoSAIC run to the next.

    Parameters
    ----------
    sankey_list : list of np.ndarray
        Each entry contains the clustering of a single MoSAIC run.
    output_path : str
        Directory path prefix for saving figures.
    """
    n_iterations = len(sankey_list)
    # --- Combined figure: all consecutive comparisons side by side ---
    fig, axs = plt.subplots(1, n_iterations - 1, figsize=(5, 8))
    if n_iterations - 1 == 1:          # subplots returns single Axes, not array
        axs = [axs]
    for i in range(n_iterations - 1):
        sankey(sankey_list[i], sankey_list[i + 1], aspect=10, ax=axs[i])
        pplt.text(0.0, 1.0, f'Run {i}', size=18, ha='left', ax=axs[i],
                  transform=axs[i].transAxes, contour=False)
        if i == n_iterations - 2:
            pplt.text(1.0, 1.0, f'Run {i+1}', size=18, ha='right', ax=axs[i],
                      transform=axs[i].transAxes, contour=False)
    plt.subplots_adjust(wspace=0.05)
    savefig(f'{output_path}/Sankey_AllIterations.pdf')




def sankey_scores(cluster_list, noise_label=' ', labels=None):
    """Scores between consecutive runs of a sankey-style label list.

    Parameters
    ----------
    cluster_list : list of np.ndarray
        Each entry contains the clustering of a single MoSAIC run.
    noise_label : str
        Label used to denote noise or unassigned points in the clustering.
        These are excluded from the scoring.
    labels : list of str, optional
        List of labels for output identification.
    """
    n = len(cluster_list)
    if labels is None:
        labels = [f'run {i}' for i in range(n)]
    if len(labels) != n:
        raise ValueError(f'{len(labels)} labels given for {n} clusterings')

    rows = []
    for i in range(len(cluster_list) - 1):
        left = np.asarray(cluster_list[i])
        right = np.asarray(cluster_list[i + 1])
        if len(left) != len(right):
            raise ValueError(
                f"'{cluster_list[i]}' and '{cluster_list[i + 1]}' have different numbers "
                f"of points ({len(left)} vs {len(right)})."
            )

        # exclude the ' ' overflow bucket from scoring
        mask = np.ones(len(left), dtype=bool)
        if noise_label is not None:
            mask = (left != noise_label) & (right != noise_label)
        l, r = left[mask], right[mask]

        # counts table = ribbon widths, since each point has weight 1
        ct = pd.crosstab(l, r).to_numpy().astype(float)
        total = ct.sum()

        # optimal cluster-to-cluster matching (maximize matched mass)
        ri, ci = linear_sum_assignment(-ct)
        matched = ct[ri, ci].sum()

        rows.append({
            'from': labels[i],
            'to': labels[i + 1],
            'ari': adjusted_rand_score(l, r),
            'nmi': normalized_mutual_info_score(l, r),
            'matched_flow': matched / total,        # best-case "stayed put" fraction
            'raw_diagonal': np.trace(ct) / total,   # literal diagram diagonal
        })
    return pd.DataFrame(rows)