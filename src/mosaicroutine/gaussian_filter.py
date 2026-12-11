import numpy as np
import mosaic as mosaic
from mosaicroutine.utils import perform_MoSAIC_clustering

from scipy.ndimage import gaussian_filter as _gaussian_filter


class GaussianFilter:
    """Class to derive best Gaussian filter value (t_GF, sigma).
    It is recommended to use the survival/escape time as method of derivation.

    The optimal choice of t_GF/sigma is the value at which the
    survival probability does not change anymore for larger t_GF/sigma values.
    Note: t_GF = 2*sigma*dt, where sigma describes the width of the filter.
    
    Parameters
    ----------
    input_features: np.array,
        Shape (K,M,N) with K trajectories, M rows and N columns.
        Input data with features as columns and rows as time steps.
    resolution_parameter: float,
        Resolution parameter for clustering.
    sigma: np.array, 
        Array with different filter values to scan through.

    Attributes
    ----------
    rmsd: np.array,
        Root mean square deviation of trajectory

    Example
    -------
    >>  input_features = io.load_npArray(input_file)[:,::10,:]
    >>  sigma = np.array([0, 5, 10, 15, 20, 25, 30])
    >>  gf_sigma = gf.GaussianFilter(
                        input_features,
                        0.5,
                        sigma,
                        )
    >>  gf_sigma.options['rmsd'] = io.load_npArray(rmsd_file)[0, :, 1]
    >>  gf_sigma.survival_time()
    """
    ATTR = {
        "rmsd": None,
    }

    def __init__(self,
                 input_features: np.array,
                 resolution_parameter: float,
                 sigma: np.array,
                 **kwargs):
        self.input_features = input_features
        self.resolution_parameter = resolution_parameter
        # TODO: Is resolution_parameter still needed?
        self.sigma = sigma

        self.options = self.ATTR | kwargs
    
    def n_dists_in_cluster(self, ):
        """Derive number of clusters present for a fixed resolution parameter
        and a set of filter parameters (self.sigma).
        The optimal value is to chose where the increase in number of clusters
        flattens and converges towards a constant value.
        
        Returns
        -------
        n_dists: int, number of distances in clusters with at least 3 distances
        """
        n_dists = []
        for s in self.sigma:
            print(s)
            _, clusters_sorted = perform_MoSAIC_clustering(
                _gaussian_filter(self.input_features,
                                 sigma=(0,s,0),
                                 mode='nearest'
                                ).reshape(-1, self.input_features.shape[-1]),
                self.resolution_parameter,
            )
            temp_n_dists = [cluster for cluster in clusters_sorted if len(cluster) >= 3]
            n_dists.append(len(np.concatenate(temp_n_dists)))
        return n_dists
    
    def survival_time(self,
                    epsilon: float = None,
                    max_lag: float = 200,):
        """Derive survival time of trajectory within interval epsilon.
        You should provide the RMSD of the trajectory as input
            gf.options['rmsd'] = np.loadtxt('rmsd.txt')
            (see the optional flag `-rmsd` in `run_MoSAIC_routine.py`)
        
        Otherwise, you can derive the RMSD for your input features.
        However, this is not recommended as it is more unstable and ill defined.

        Parameters
        ----------
        epsilon: float, interval defining a stable state.
                    If trajectory leaves this interval, it is considered an escape.
        max_lag: float, maximum time lag for which a survival probability is calculated [frames]

        Return
        ------
        lags: np.array, time lags for which escape probability is calculated [frames]
        probs: list of np.array, survival probabilities for each sigma value to remain within interval
        """
        def calculate_rmsd(trajectory_features, reference=None):
            """
            Calculates RMSD for each frame in a trajectory relative to a reference.

            Parameters:
            -----------
            trajectory_features : np.ndarray, shape (n_frames, n_features)
                The time-series data of your distances.
            reference : np.ndarray, shape (n_features,), first frame is None is given
            """
            if reference is None:
                if trajectory_features.ndim == 3:
                    reference = trajectory_features[0, 0, :]
                else:
                    reference = trajectory_features[0, :]
            diff = trajectory_features - reference

            # Average over features -> shape (n_frames,)
            mean_squared = np.mean(diff**2, axis=-1)

            return np.sqrt(mean_squared)
        
        def compute_survival_probability(trajectory, epsilon, max_lag=200, step=10):
            """Derive survival probabiltiy of trajectory frames to stay within a window epsilon
            The probability derive the fraction of starting frames that are still in the
            chosen window after the lag time expires.
            """
            traj = np.asarray(trajectory)
            # Transform single file into 2D shape
            if traj.ndim == 1:
                traj = traj[np.newaxis, :]

            n_traj, n_frames = traj.shape
            start_frames = np.arange(0, n_frames - max_lag, step)
            # For each starting frame, find the first time traj exits the epsilon range
            first_exit = np.full((n_traj, len(start_frames)), max_lag + 1)

            for i, t0 in enumerate(start_frames):
                x0 = traj[:, t0][:, np.newaxis]
                window = traj[:, t0 : t0 + max_lag + 1]
                exits = np.abs(window - x0) > epsilon
                any_exit = np.any(exits, axis=1)
                first_idx = np.argmax(exits, axis=1)
                first_exit[any_exit, i] = first_idx[any_exit]

            # P(survive to lagtime lag) = fraction of starts where first exit time > lag
            lags = np.arange(0, max_lag + 1)
            survival_prob = np.array([np.mean(first_exit > lag) for lag in lags])

            return lags, survival_prob

        if self.options['rmsd'] is None:
            rmsd = calculate_rmsd(self.input_features,
                                  reference=np.mean(self.input_features, axis=0)
            )
        else:
            rmsd = self.options['rmsd']
        if epsilon is None:
            epsilon = np.median(np.abs(np.diff(rmsd)))
        print('epsilon interval:', np.around(epsilon, 4))

        probs = []

        for sigma in self.sigma:
            # Applicable to multiple trajectories
            _sigma = (0, sigma) if rmsd.ndim == 2 else sigma
            coords = rmsd.copy() if sigma == 0 else _gaussian_filter(rmsd, sigma=_sigma, mode='nearest')
            lags, prob = compute_survival_probability(coords, epsilon=epsilon, max_lag=max_lag)
            probs.append(prob)

        return lags, probs