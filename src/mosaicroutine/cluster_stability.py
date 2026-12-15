import numpy as np
#import mosaic as mosaic
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score
from mosaicroutine.utils import perform_MoSAIC_clustering
from collections import Counter


class ClusterStability():
    """Verify the stability of MoSAIC clustering based on the derived
    optimal t_GF/sigma and gamma values.

    After choosing an appropriate filter (t_GF/sigma) and resolution (gamma)
    value it is crucial to verify that the clustering is reliable and stable.
    
    Parameters
    ----------
    input_features: np.array,
        Shape (K,M,N) with K trajectories, M rows and N columns.
        Input data with features as columns and rows as time steps.
    resolution_parameter: float,
        Resolution parameter for clustering.
    n_iterations: int, default=5,
        Number of iterations for stability analysis.
    corr_metric: str, default='correlation',
        Correlation metric to use for MoSAIC clustering
        ("correlation", "NMI", "GY", "JSD")

    Attributes
    ----------
    partitions: list,
        Resulting ndx list for each iteration of MoSAIC clustering.

    Example
    -------
    >>  input_features = io.load_npArray(data_file)
    >>  clusterStability = cs.ClusterStability(
                                input_features,
                                0.5,
                                10,
                                'correlation'
                                )
    >>  clusterStability.multiple_mosaic_runs(n_iterations=10)
    >>  clusterStability.normalized_mutual_info()
    >>  final_clusters = cs.ClusterStability._assign_features_to_clusters(
                            clusterStability.ATTR['partitions']
                            )
    """
    ATTR = {
        "partitions": [],
    }
    

    def __init__(self,
                 input_features: np.array,
                 resolution_parameter: float,
                 n_iterations: int = 5,
                 corr_metric: str = 'correlation',
                 **kwargs):
        self.input_features = input_features.reshape(-1, input_features.shape[-1])
        self.resolution_parameter = resolution_parameter
        self.n_iterations = n_iterations
        self.corr_metric = corr_metric

    def _clusters_to_membership(self, partition):
        if len(partition) < 1:
            raise ValueError('No partitions found! Please run multiple_mosaic_runs() first.')

        n_nodes = max((max(c) for c in partition if len(c) > 0), default=-1) + 1
        membership = np.full(n_nodes, -1, dtype=int)
        for cluster_id, cluster in enumerate(partition):
            for node in cluster:
                membership[node] = cluster_id
        return membership
    
    def adjusted_rand_index(self, ):
        """Derive the adjusted rand index for all MoSAIC clusterings
        Values of ARI:
            - Above 0.8 are interpreted as stable clustering,
            - Between 0.6 and 0.8 one should look what is the reason for the instability,
            - Below 0.6 the clustering is deemed not stable and different parameters should be
            considered or the data does simply not allow for a stable clustering."""

        if len(self.ATTR['partitions']) < 2:
            raise ValueError('At least two MoSAIC clusterings are required!')

        membership_partitions = [
            self._clusters_to_membership(partition) 
            for partition in self.ATTR['partitions']
        ]
        ARI = []
        for i, p_i in enumerate(membership_partitions):
            for j, p_j in enumerate(membership_partitions):
                if i < j:
                    ARI.append(adjusted_rand_score(p_i, p_j))
        return ARI
    
    def normalized_mutual_info(self):
        """Derive pairwise NMI for all MoSAIC clusterings.
        Values of NMI:
            - Above 0.9 are interpreted as stable clustering,
            - Between 0.8 and 0.9 one should look what is the reason for the instability,
            - Below 0.8 the clustering is deemed not stable and different parameters should be
            considered or the data does simply not allow for a stable clustering."""
        if len(self.ATTR['partitions']) < 2:
            raise ValueError('At least two MoSAIC clusterings are required!')
    
        membership_partitions = [
            self._clusters_to_membership(partition)
            for partition in self.ATTR['partitions']
        ]
    
        NMI = []
        for i, p_i in enumerate(membership_partitions):
            for j, p_j in enumerate(membership_partitions):
                if i < j:
                    NMI.append(normalized_mutual_info_score(p_i, p_j))
    
        return NMI

    def multiple_mosaic_runs(self, ):
        """Perform several MoSAIC clusterings and derive the similarity of each clustering."""
        if self.n_iterations < 2:
            raise ValueError('At least two MoSAIC clusterings are required!')
        for i in range(self.n_iterations):
            print('Run', i)
            _, clusters_sorted = perform_MoSAIC_clustering(
                self.input_features,
                resolution_parameter=self.resolution_parameter,
                corr_metric=self.corr_metric
            )
            self.ATTR['partitions'].append(clusters_sorted)
        
    def _assign_features_to_clusters(n_evaluations):
        """Assign each feature to the cluster they are most often part of.
        Note, ensure a good/high stability of the clustering.

        Parameters
        ----------
        n_evaluations: list, each list entry contains the clustering of a single run

        Return
        ------
        assigned_clustering: list, list of np.objects containing the final clustering
        """
        # Count how many times each exact cluster appears across all runs
        cluster_counts = Counter()
        for eval_arr in n_evaluations:
            for cluster in eval_arr:
                cluster_counts[frozenset(cluster)] += 1

        # Get all indices present in the clustering
        all_indices = np.unique(np.hstack(n_evaluations[0]))

        # For every index (idx), find the cluster it was most often part of
        most_populated_cluster_idx = {}
        for idx in all_indices:
            # Find all clusters this index ever appeared in
            containing_clusters = [c for c in cluster_counts.keys() if idx in c]

            # Select the cluster with the highest count
            best_cluster = max(containing_clusters, key=lambda c: cluster_counts[c])
            most_populated_cluster_idx[idx] = best_cluster

        # Group indices together if they share the same most populated cluster
        final_groups = {}
        for idx, best_cluster in most_populated_cluster_idx.items():
            if best_cluster not in final_groups:
                final_groups[best_cluster] = []
            final_groups[best_cluster].append(idx)

        # Convert to list of lists, sort them, and filter out small clusters
        assigned_clustering = [sorted(group) for group in final_groups.values()]
        # Sort the final clusters by size (largest first)
        assigned_clustering.sort(key=len, reverse=True)

        return np.array(assigned_clustering, dtype=object)

    @staticmethod
    def _preprocess_sankey_list(cluster_list, max_clusters=10):
        """Preprocess a list of clusterings for sankey plotting which can be
        used to visualize the similarity and stability of the clustering.

        Parameters
        ----------
        cluster_list : list of arrays/lists
            Each element is a clustering (array of lists of idx values),
            e.g. clusterStability.ATTR['partitions'].
        max_clusters : int
            Maximum number of clusters to label individually; rest assigned 'Noise'.

        Returns
        -------
        final_zipped_list_str : list of np.ndarray
            One string-array per iteration, aligned by distance idx,
            containing cluster labels (or 'Noise').
        """
        # Sort idxs within each cluster (ascending)
        #TODO: This fails if only a single cluster exists, [list(...)]
        sorted_clustering_list = [[sorted(lst) for lst in arr] for arr in cluster_list]

        # Create mask: cluster name (integer) for each distance idx
        mask_list = []
        for arr in sorted_clustering_list:
            mask_list.append([np.full_like(lst, i) for i, lst in enumerate(arr)])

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

        # Convert to strings; clusters beyond max_clusters -> 'Noise'
        final_zipped_list_str = [
            np.where(arr < max_clusters, arr.astype(str), ' ')
            for arr in final_zipped_list
        ]

        return final_zipped_list_str
