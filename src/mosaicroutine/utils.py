import numpy as np
import mosaic as mosaic
import matplotlib.pyplot as plt
import prettypyplot as pplt
import pandas as pd

from pysankey.sankey import sankey # https://pypi.org/project/pysankeybeta/
from scipy.optimize import linear_sum_assignment
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score


def perform_MoSAIC_clustering(
        input_features,
        resolution_parameter=0.5,
        corr_metric='correlation'):
    """Perform MoSAIC clustering on input features
    
    Parameters
    ----------
    input_features: np.array,
        shape (n_samples, n_features),
        input features for clustering
    resolution_parameter: float, default=0.5,
        Controls minimal internal correlation of clusters
    corr_metric: str, default='correlation',
        Correlation metric to use for MoSAIC clustering
        ("correlation", "NMI", "GY", "JSD")
    
    Returns
    -------
    correlation_matrix: np.array,
        shape (n_features, n_features),
        derived correlation matrix (not yet ordered by clusters)
    clusters_sorted: list of lists,
        sorted clusters from largest to smallest
    score: float,
        score of the clustering (the higher the better)
    """

    sim = mosaic.Similarity(metric=corr_metric)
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

    return correlation_matrix, clusters_sorted, clustering.score(correlation_matrix)

def preprocess_sankey_list(cluster_list, max_clusters=10):
    """Preprocess a list of clusterings for sankey plotting.

    Parameters
    ----------
    cluster_list : list of arrays/lists
        Each element is a clustering (array of lists of idx values),
        e.g. clusterStability.partitions.
    max_clusters : int
        Maximum number of clusters to label individually; clusters beyond
        this index are merged into the noise bucket ' '.

    Returns
    -------
    final_zipped_list_str : list of np.ndarray
        One string-array per iteration, aligned by distance idx,
        containing cluster labels (or ' ' for noise).
    """
    # Sort idxs within each cluster (ascending)
    sorted_clustering_list = [[sorted(lst) for lst in arr] for arr in cluster_list]

    # Create mask: cluster name (integer) for each distance idx
    mask_list = [[np.full_like(lst, i) for i, lst in enumerate(arr)]
                 for arr in sorted_clustering_list]

    # Zip: {distance idx: cluster name} for each iteration
    zipped_list = [
        dict(zip(np.concatenate(sorted_clustering_list[j]),
                 np.concatenate(mask_list[j])))
        for j in range(len(sorted_clustering_list))
    ]

    # Sort by distance idx so all iterations are aligned
    sorted_zipped_list = [dict(sorted(zd.items())) for zd in zipped_list]

    # Flatten to arrays
    final_zipped_list = [np.array(list(zd.values())) for zd in sorted_zipped_list]

    # Convert to strings; clusters beyond max_clusters -> ' '
    return [np.where(arr < max_clusters, arr.astype(str), ' ')
            for arr in final_zipped_list]

####################
## Plotting utils ##
####################

def savefig(path: str) -> None:
    """Save generated plot in 'path' and print out 'path' for easier access"""
    pplt.savefig(path, bbox_inches='tight')
    print(path)
    plt.close()

def plot_sankey_flow(sankey_list, sankey_labels=None):
    """Plot Sankey/flow diagrams between consecutive MoSAIC iterations.

    Shows how cluster assignments change from one MoSAIC run to the next.

    Parameters
    ----------
    sankey_list : list of np.ndarray
        Each entry contains the clustering of a single MoSAIC run.
    """
    if sankey_labels is None:
        sankey_labels = [f'Run {i}' for i in range(len(sankey_list))]
    n_iterations = len(sankey_list)
    # --- Combined figure: all consecutive comparisons side by side ---
    fig, axs = plt.subplots(1, n_iterations - 1, figsize=(5, 8))
    if n_iterations - 1 == 1:          # subplots returns single Axes, not array
        axs = [axs]

    panel_tops = []
    for i in range(n_iterations - 1):
        sankey(sankey_list[i], sankey_list[i + 1], aspect=10, ax=axs[i])
        panel_tops.append(axs[i].get_ylim()[1])

    # Set y-limits to be the same across all subplots for better comparison
    ymin, ymax = np.min([ax.get_ylim()[0] for ax in axs]), np.max([ax.get_ylim()[1] for ax in axs])
    for ax in axs:
        ax.set_ylim(ymin, ymax)

    # Add labels to each panel
    panel_frac = lambda y: (y - ymin) / (ymax - ymin)
    for i in range(n_iterations - 1):
        pplt.text(-0.1, panel_frac(panel_tops[i]), sankey_labels[i], size=18, ha='left', ax=axs[i],
                  transform=axs[i].transAxes, contour=False)
        if i == n_iterations - 2:
            pplt.text(1.0, panel_frac(panel_tops[i]), sankey_labels[i + 1], size=18, ha='right', ax=axs[i],
                      transform=axs[i].transAxes, contour=False)
    plt.subplots_adjust(wspace=0.05)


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


def plot_resolution_scan(thresholds, scores, output_path=None):
    """Plot the mean MoSAIC score (+/- std) against the resolution parameter.

    Parameters
    ----------
    thresholds: np.array,
        Scanned gamma values.
    scores: np.array, shape (n_thresholds, n_repeats),
        MoSAIC score of each repeated clustering.
    output_path: str, optional,
        If given, the figure is saved to '<output_path>/ClusteringScan.pdf'.
    """
    scores = np.atleast_2d(scores)
    fig, ax = plt.subplots()
    ax.errorbar(thresholds, scores.mean(axis=1), yerr=scores.std(axis=1),
                fmt='o', color='tab:blue', capsize=3)
    ax.set_xlabel(r'$\gamma$')
    ax.set_ylabel('MoSAIC score')
    if output_path is not None:
        savefig(f'{output_path}/ClusteringScan.pdf')
