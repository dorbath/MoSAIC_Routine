#!/usr/bin/env python3

"""This script is an example/guideline to run the MoSAIC routine.
The required steps are outlined.
Not all steps must be executed, but the user can choose which steps to run.
"""

__author__ = "Emanuel Dorbath"

import numpy as np
import mosaicroutine.inout as io
import mosaicroutine.gaussian_filter as gf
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
    help='File that contains labels for each feature/column',
)
@click.option(
    '--rmsd-file',
    '-rmsd',
    'rmsd_file',
    type=click.STRING,
    default=None,
    help='File that contains RMSD values for each frame',
)
def main(input_file, output_path, label_file, rmsd_file):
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
    output_path: Path, to folder in which resulting figures/files are stored
    label_file: string, file with names of each feature/column (optional)
    rmsd_file: string, file with time dependent rmsd (optional)
    """

    #print('Only every 10th frame is take!!!')
    input_features = io.load_npArray(input_file)[:,::10,:]
    #input_features = io.load_npArray(input_file)
    input_labels = io.load_npArray(label_file, dtype=str)[0] if label_file is not None else None
    dt = 0.02  # 20ps time step

    ########################################
    # Obtain optimal Gaussian filter value #
    ########################################
    print('\nOptimal Gaussian filter value')

    """
    |===========================|
    |CHOICE OF BEST FILTER VALUE|
    |===========================|
    |The optimal choice of t_GF/sigma is the value at which the
    |survival probability does not change anymore for larger t_GF/sigma values,
    |i.e. the change of the escape time between different filter values
    |approaches 0 w/o or only little overshooting.
    |
    |Important:
    |Be aware that if the iterated t_GF/sigma values are not equally space there
    |might be artifacts in the change of escape time
    |
    |Note: t_GF = 2*sigma*dt, where sigma describes the width of the filter.
    """

    sigma = np.array([0, 5, 10, 15, 20, 25, 30])
    gf_sigma = gf.GaussianFilter(
        input_features,
        0.5,
        sigma)

    if rmsd_file is not None:
        #HP35: '/data/evaluation/MoSAIC_routine/hp35/hp35.rmsd_CA_3-33'
        #PDZ3'/data/evaluation/MoSAIC_routine/pdz3/rmsd_cis_trans_100x1mus_10-108.xvg'
        rmsd = io.load_npArray(rmsd_file)[0, :, 1]
        gf_sigma.options['rmsd'] = rmsd
    lags, probs = gf_sigma.survival_time()

    plt.figure()
    for i, s in enumerate(gf_sigma.sigma):
        if i == 0:
            plt.plot(lags * dt, probs[i], lw=0.8, color='black', label='unfiltered')
        else:
            plt.plot(lags * dt, probs[i], lw=0.8, label=r'$t_{\text{GF}}=%.1f\,$ns' % (2*s*dt))
    plt.xlabel('Time lag [ns]')
    plt.ylabel(r'$W(\epsilon, t)$')
    plt.grid(True, alpha=0.3)
    plt.ylim(0, 1.1)
    plt.xlim(lags[0]*dt, int(lags[-1]/4)*dt)
    pplt.legend(outside='right')
    utils.savefig(f'{output_path}/escape_time_zoom.pdf')

    escapeTime_change_sigma = np.diff(probs, axis=0) # change wrt different sigma
    plt.figure()
    plt.axhline(0, color='black', ls='--', lw=0.8, alpha=0.7)
    for i, s in enumerate(gf_sigma.sigma[:-1]):
        if i == 0:
            plt.plot(lags * dt, escapeTime_change_sigma[i]-escapeTime_change_sigma[i][-1],
                     lw=0.8, color='black', label='unfiltered')
        else:
            plt.plot(lags * dt, escapeTime_change_sigma[i]-escapeTime_change_sigma[i][-1],
                     lw=0.8, label=r'$t_{\text{GF}}=%.1f\,$ns' % (2*s*dt))
    plt.xlabel('Time lag [ns]')
    plt.ylabel(r'$\Delta W(\epsilon, t)_{\mathrm{filter}}$')
    plt.grid(True, alpha=0.3)
    plt.ylim(-0.2, 0.2)
    plt.xlim(lags[0]*dt, lags[-1]*dt)
    pplt.legend(outside='right')
    utils.savefig(f'{output_path}/escape_time_change_sigma.pdf')

    escapeTime_change_lag = np.diff(probs, axis=1) # change wrt lag time
    plt.figure()
    plt.axhline(0, color='black', ls='--', lw=0.8, alpha=0.7)
    for i, s in enumerate(gf_sigma.sigma):
        if i == 0:
            plt.plot(lags[:-1] * dt, escapeTime_change_lag[i], lw=0.8, color='black', label='unfiltered')
        else:
            plt.plot(lags[:-1] * dt, escapeTime_change_lag[i], lw=0.8, label=r'$t_{\text{GF}}=%.1f\,$ns' % (2*s*dt))
    plt.xlabel('Time lag [ns]')
    plt.ylabel(r'$\Delta W(\epsilon, t)_{\mathrm{lag}}$')
    plt.grid(True, alpha=0.3)
    plt.ylim(-0.02, 0.02)
    plt.xlim(lags[0]*dt, lags[-1]*dt)
    pplt.legend(outside='right')
    utils.savefig(f'{output_path}/escape_time_change_lag.pdf')


    # Number of features that are part of a cluster (>=3 features)
    # Note: this requires already a good estimation of the resolution parameter
    #n_clusters = gf_sigma.n_dists_in_cluster()
    #plt.plot(2*gf_sigma.sigma*dt, n_clusters, lw=0.8, color='black')
    #plt.xlabel(r'$t_{\text{GF}}$ [ns]')
    #plt.ylabel(r'\#features')
    #plt.grid(True, alpha=0.3)
    #utils.savefig(f'{output_path}/n_features_gaussian_filter.pdf')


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

    #best_sigma = 4/(2*dt) # t_GF = 4ns => sigma = 10 frames HP35
    best_sigma = 8/(2*dt) # t_GF = 8 => sigma = 20 frames PDZ3
    resPara = rp.ResolutionParameter(
        _gaussian_filter(input_features,
                         sigma= (0, best_sigma, 0),
                         mode='nearest',
                        ).reshape(-1, input_features.shape[-1]),
    )
    resPara.derive_corr_matrix()

    # This simple thresholding typically overestimates gamma
    threshold = resPara.simple_thresholding(
        n_entries=40
    )
    print('simple thresholding:', np.around(threshold, 3))

    thresholds = [.4, .45, .5, .55, .6, .65, .7]

    sankey_cluster_list = []
    for t in thresholds:
        print(t)
        _, cluster_list = utils.perform_MoSAIC_clustering(
            _gaussian_filter(input_features,
                             sigma=(0, best_sigma, 0),
                             mode='nearest'
                            ).reshape(-1, input_features.shape[-1]),
            resolution_parameter=t,
        )
        cluster_list = cs.ClusterStability._preprocess_sankey_list(
            [cluster_list],
            max_clusters=10
        )
        sankey_cluster_list.append(cluster_list[0])
    print(utils.sankey_scores(sankey_cluster_list, noise_label=' ',
                              labels=[f'{t}' for t in thresholds]))


    #n_features = [3, 5, 7, 10]
    #bins = [50]
    #t_arr, n_arr, b_arr = [], [], []
    #corr_feature = []
    #for t, n, b in itertools.product(thresholds, n_features, bins):
    #    t_arr.append(t)
    #    n_arr.append(n)
    #    b_arr.append(b)
    #    corr_feature.append(resPara.highly_correlated_features(corr_threshold=t, n_features=n, bins=b))
    #    print(f'Threshold {t}, n_features {n}, bins {b}')
    #corr_feature = np.array(corr_feature)
    #zmin, zmax = np.nanmin(corr_feature[:-1,:]), np.nanmax(corr_feature[:-1,:])

    #fig, (ax1, ax2) = plt.subplots(2, 1, sharex=True)
    #_scatter1 = ax1.scatter(t_arr, n_arr, c=corr_feature[:, 0], s=20, cmap='pastel6', vmin=zmin, vmax=zmax)
    #plt.colorbar(_scatter1, ax=ax1, label=r'$\gamma_{\mathrm{max}}$')
    #ax1.set_ylabel(r'\# features')
    #ax1.set_xticks(thresholds)
    #ax1.set_yticks(n_features)
    #ax1.set_xlim(min(thresholds)-0.02, max(thresholds)+0.02)
    #ax1.set_ylim(min(n_features)-1, max(n_features)+1)

    #_scatter2 = ax2.scatter(t_arr, n_arr, c=corr_feature[:, 1], s=20, cmap='pastel6', vmin=zmin, vmax=zmax)
    #plt.colorbar(_scatter2, ax=ax2, label=r'$\gamma_{\mathrm{median}}$')
    #ax2.set_xlabel(r'Correlation threshold')
    #ax2.set_xticks(thresholds)
    #ax2.set_yticks(n_features)
    #ax2.set_xlim(min(thresholds)-0.02, max(thresholds)+0.02)
    #ax2.set_ylim(min(n_features)-1, max(n_features)+1)
    #utils.savefig(f'{output_path}/optimal_resolution.pdf')

    #print('Highest theshold peak', np.nanmedian(corr_feature[:, 0]))
    #print('Median threshold value (recommended)', np.nanmedian(corr_feature[:, 1]))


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

    # Choose your best tGF and gamma value derived from above
    # or through other means and check its stability

    optimal_tGF = 4 # t_GF = 4ns => sigma = 10 frames HP35
    optimal_gamma = 0.72 # HP35 (in analysis 0.78)
    #optimal_tGF = 8 # t_GF = 8 => sigma = 20 frames PDZ3
    #optimal_gamma = 0.45 # PDZ3 (in analysis 0.5)
    optimal_tGF = 8 # t_GF = 8 => sigma = 20 frames PDZ2L
    optimal_gamma = 0.5 # PDZ2L (in analysis 0.6)

    optimal_sigma = optimal_tGF/(2*dt)
    n_iterations = 10

    clusterStability = cs.ClusterStability(
        input_features,
        optimal_gamma,
        optimal_sigma,
    )
    clusterStability.multiple_mosaic_runs(n_iterations=n_iterations)
    preprocessed_sankey_list = clusterStability._preprocess_sankey_list(
        clusterStability.ATTR['partitions'],
        max_clusters=10)
    utils.plot_sankey_flow(preprocessed_sankey_list, output_path=output_path)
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

    final_clusters = cs.ClusterStability._assign_features_to_clusters(clusterStability.ATTR['partitions'])

    mosaic.utils.save_clusters(f'{output_path}/clusters_gamma{optimal_gamma}_tGF{np.around(optimal_sigma,1)}.ndx', final_clusters)

    for fc in final_clusters:
        print(input_labels[fc])


if __name__ == '__main__':
    main()
