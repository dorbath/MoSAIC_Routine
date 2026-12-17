#!/usr/bin/env python3

"""This script is an example/guideline to run the MoSAIC routine.
The required steps are outlined.
Not all steps must be executed, but the user can choose which steps to run.
"""

__author__ = "Emanuel Dorbath"

import numpy as np
import mosaicroutine.inout as io
import mosaicroutine.resolution_parameter as rp
import mosaicroutine.cluster_stability as cs
import mosaicroutine.utils as utils
import mosaic
import click
import itertools
from scipy.ndimage import gaussian_filter as _gaussian_filter

# Plotting settings
import prettypyplot as pplt
import matplotlib.pyplot as plt
pplt.colors.load_cmaps()
pplt.use_style(colors='pastel_autumn', true_black=False)
rc_fonts = {'figure.figsize': (plt.rcParams['figure.figsize'][0]*2/3,
                               plt.rcParams['figure.figsize'][1]*2/3),
            'font.size': 15,
            'font.weight': 'bold',
            'legend.fontsize': 5}
plt.rcParams.update(rc_fonts)


@click.command(
    no_args_is_help='-h',
    help='Run the MoSAIC routine.'
)
@click.option(
    '--input-file',
    '-i',
    'input_file',
    required=True,
    type=click.Path(),
    help='Path to feature file (e.g. contact distances)',
)
@click.option(
    '--output-path',
    '-o',
    'output_path',
    required=True,
    type=click.Path(),
    help='Path to safe output files',
)
@click.option(
    '--label-file',
    '-label',
    'label_file',
    type=click.STRING,
    default=None,
    help='File that contains labels for each feature/column (optional)',
)
@click.option(
    '--min-gamma',
    '-minG',
    'min_gamma',
    type=click.FLOAT,
    default=0.4,
    help='Minimum resolution parameter to use for scan (default=0.4)',
)
@click.option(
    '--max-gamma',
    '-maxG',
    'max_gamma',
    type=click.FLOAT,
    default=0.9,
    help='Maximum resolution parameter to use for scan (default=0.9)',
)
@click.option(
    '--corr_metric',
    '-metric',
    'corr_metric',
    type=click.STRING,
    default='correlation',
    help='Correlation metric to use for MoSAIC clustering (default=correlation)',
)
def main(input_file, output_path, label_file, min_gamma, max_gamma, corr_metric):
    """This routine helps to find the 'optimal' hyperparameters required for MoSIAC:
        - filter value of features (t_GF, sigma)
        - resolution parameter (gamma)
    See the individual classes/functions on the methods to derive them.

    Furthermore, we verify the stability of the clustering for the chosen hyperparameters.
    Obviously, this is not a perfect estimation but a good initial guess.

    Parameters
    ----------
    input_file: Path, to features file(s) with columns as feature and rows as frames.
                For multiple files, the prefix must match (/path/to/files* is loaded then)
    label_file: string, file with names of each feature/column (optional)
    min_gamma: float, minimum resolution parameter to use for scan (default=0.4)
    max_gamma: float, maximum resolution parameter to use for scan (default=0.9)
    corr_metric: string, correlation metric to use for MoSAIC clustering (default='correlation')
    output_path: Path, to folder in which resulting figures/files are stored
    """
    input_features = io.load_npArray(input_file)[:,::5,:]
    #input_features = io.load_npArray(input_file)
    input_labels = io.load_npArray(label_file, dtype=str)[0] if label_file is not None else None

    dt = 0.02  # 20ps time step
    best_sigma = 4/(2*dt) # t_GF = 4ns => sigma = 10 frames HP35
    #best_sigma = 8/(2*dt) # t_GF = 8 => sigma = 20 frames PDZ3
    best_sigma = 20
    input_features = _gaussian_filter(
        input_features,
        sigma=(0,best_sigma,0),
        mode='nearest',
    )
    print(input_features.shape)

    #######################################
    # Obtain optimal resolution parameter #
    #######################################
    print('\nOptimal resolution parameter')
    """
    |=========================================|
    |CHOICE OF BEST RESOLUTION PARAMETER VALUE|
    |=========================================|
    |MoSAIC has to main purposes: 1) reduction of dimensionality and 2) finding
    |features of similar motion by clustering them.
    |However, the choice of gamma has typically two effects:
    |    - larger gamma: more but smaller clusters of high correlation
    |    - smaller gamma: fewer but larger clusters of small correlation
    |Therefore, one has to balance the size of the clusters with the inter-cluster
    |correlation which is a problem/system dependent choice.
    |
    |Here we propose a scan through a 2D grid of two parameters:
    |Select only features that show a correlation of >THRESHOLDS for at least N_FEATURES!
    |
    |For each feature of this subset we derive the correlations and split them by
    |a threshold into high and small correlations.
    |For one of the 2D grid points we then derive the median of all theshold values.
    |    (or alternatively the most often observed threshold
    |    but this can have issues as there can be multiple of same height)
    |These values are shown in the figure below.
    |
    |Finally, we say the optimal estimation of the resolution parameter (gamma) is
    |the median value across the grid values.
    """
    resPara = rp.ResolutionParameter(
        input_features.reshape(
            -1, input_features.shape[-1]
        ),
    )
    resPara.derive_corr_matrix()

    # This simple thresholding typically overestimates gamma
    threshold = resPara.simple_thresholding(
        n_entries=np.shape(resPara.correlation_matrix)[0]//10
    )
    print('simple thresholding:', np.around(threshold, 3))

    thresholds, scores, sankey_cluster_list = resPara.scan_resolution(
        min_gamma=min_gamma,
        max_gamma=max_gamma,
        n_repeats=5,
        corr_metric=corr_metric,
        output_path=output_path,
    )
    print(thresholds)
    print(scores)
    print(sankey_cluster_list)

    #thresholds = np.around(np.linspace(
    #                    min_gamma, max_gamma,
    #                    int((max_gamma - min_gamma) / 0.05)+1
    #                ), 2)
    #sankey_cluster_list = []
    #scores = []
    #for t in thresholds:
    #    temp_score = []
    #    for _ in range(5):
    #        _, cluster_list, score = utils.perform_MoSAIC_clustering(
    #            input_features.reshape(
    #                -1, input_features.shape[-1]
    #            ),
    #            resolution_parameter=t,
    #            corr_metric=corr_metric
    #        )
    #        temp_score.append(score)
    #    scores.append(temp_score)
    #    cluster_list = cs.ClusterStability._preprocess_sankey_list(
    #        [cluster_list],
    #        max_clusters=10
    #    )
    #    sankey_cluster_list.append(cluster_list[0])
    #    print(f'{t}: {np.around(temp_score, 3)}, {np.around(np.mean(temp_score), 3)}, {np.around(np.std(temp_score), 3)}')
    #    plt.scatter(t, np.mean(temp_score), color='tab:blue', s=50)
    #plt.xlabel(r'$\gamma$')
    #plt.ylabel('MoSAIC score')
    #utils.savefig(f'{output_path}/ClusteringScan.pdf')
    #
    #utils.plot_sankey_flow(
    #    sankey_cluster_list,
    #    sankey_labels=[fr'$\gamma={t}$' for t in thresholds]
    #)
    #utils.savefig(f'{output_path}/Sankey_ClusteringScan.pdf')
    #print(utils.sankey_scores(sankey_cluster_list, noise_label=' ',
    #                          labels=[f'{t}' for t in thresholds]))

    ##################################
    # Stability of MoSAIC clustering #
    ##################################
    print('\nStability of MoSAIC clustering')
    """
    |==============================|
    |ENSURE STABILITY OF CLUSTERING|
    |==============================|
    |After choosing an appropriate filter (t_GF/sigma) and resolution (gamma)
    |value it is crucial to verify that the clustering is reliable and stable.
    |
    |Therefore, several iterations of MoSAIC clustering is performed.
    |For highly stable system/parameters each iteration will reproduce the same
    |cluster. In contrast, in unstable cases there is a high variation in each
    |iteration and the clustering varies a lot. This can be quantified by
    |the adjusted random index or mutual information.
    |
    |Based on the derived clusters and after being certain that it is stable,
    |we assign remaining features that jump between some clusters to the one
    |they are most often part of, yielding the final 'optimal' clustering.
    """
    # Choose your best sigma and gamma value derived from above
    # or through other means and check its stability

    optimal_sigma = 10 # HP35
    optimal_gamma = 0.72 # HP35 (in analysis 0.78)
    #optimal_sigma = 20 # PDZ3
    optimal_gamma = 0.45 # PDZ3 (in analysis 0.5)
    #optimal_sigma = 20 # PDZ2L
    #optimal_gamma = 0.5 # PDZ2L (in analysis 0.6)

    optimal_gamma = 0.5
    n_iterations = 10

    clusterStability = cs.ClusterStability(
        input_features,
        optimal_gamma,
        n_iterations,
        corr_metric
    )
    clusterStability.multiple_mosaic_runs()
    preprocessed_sankey_list = utils.preprocess_sankey_list(
        clusterStability.partitions,
        max_clusters=10)
    print(clusterStability.scores)
    utils.plot_sankey_flow(preprocessed_sankey_list)
    utils.savefig(f'{output_path}/Sankey_AllIterations.pdf')
    print(utils.sankey_scores(preprocessed_sankey_list, noise_label=' ',
                              labels=[f'Run {i}' for i in range(len(preprocessed_sankey_list))]))

    # Derive similarity of clusterings (e.g. adjusted rand index)
    ARI = clusterStability.adjusted_rand_index()
    NMI = clusterStability.normalized_mutual_info()

    # Plot ARI distribution
    plt.hist(NMI, bins=50, range=(0, 1), alpha=0.7, color='tab:green', label='NMI')
    plt.hist(ARI, bins=50, range=(0, 1), alpha=0.7, color='tab:blue', label='ARI')
    plt.gca().axvline(0.6, 0, 1, color='tab:blue', ls='--', lw=0.5)
    plt.gca().axvline(0.8, 0, 1, color='tab:blue', ls='--', lw=0.5)
    plt.gca().axvline(0.8, 0, 1, color='tab:green', ls='--', lw=0.5)
    plt.gca().axvline(0.9, 0, 1, color='tab:green', ls='--', lw=0.5)
    plt.xlabel('ARI')
    plt.ylabel(r'Population')
    plt.grid(True, alpha=0.3)
    plt.xlim(0, 1)
    pplt.legend(outside='top')
    utils.savefig(f'{output_path}/cluster_stability.pdf')

    print('Median ARI', np.median(ARI))
    print('Median NMI', np.median(NMI))

    final_clusters = cs.ClusterStability.assign_features_to_clusters(clusterStability.partitions)

    mosaic.utils.save_clusters(f'{output_path}/clusters_gamma{optimal_gamma}.ndx', final_clusters)


if __name__ == '__main__':
    main()
