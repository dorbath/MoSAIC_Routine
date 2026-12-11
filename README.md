
This package is used as addition to MoSAIC

    https://github.com/moldyn/MoSAIC

and is used to optimize the needed hyper-parameter and verify the
clustering stability.
In the past MoSAIC was most often applied with parameters chosen by eye.
Here, we streamline the choice of parameters.

The main objectives are:

	- Choose Gaussian filter value $\sigma$
	- Choose resolution parameter $\gamma$
	- Verify stability of clustering

**See below for more detailed descriptions of each step**

For the initial implementation we use HP35 contact distances (./hp35)
(30% of all frames <0.45nm)

- data: hp35.selected_contacts
- column labels: hp35.selected_contacts.gaussian10f.labels.nocomment

The trajectory contains in total 300µs EQ simulation with a timestep of 0.02ns.

**References of interest**
- Diez2022 (Introduction MoSAIC): doi.org/10.1021/acs.jctc.2c00337
- Nagel2023 (Reference HP35): doi.org/10.1021/acs.jctc.3c00240
- Sartore2026 (Gaussian filtering): doi.org/10.1021/acs.jpclett.6c00341


----------------------------------------------------------
---- Current idea to obtain optimal MoSAIC parameters ----
----------------------------------------------------------

- *Default values*: $\sigma=0.01\cdot N_{frames}$, $\gamma=0.5$

1. Preparation/loading of data:
	- Load single/multiple contact files
	- Allow for reduced frames (every 5th/10th)
	- Concatenate all files

2. Gaussian filter $\sigma$:
	- Funktion 1: Escape time from interval $\epsilon$ as function of $\sigma$
	- Funktion 2: Number of clusters as function of $\sigma$
	- Funktion 3: Number of microstates as function of $\sigma$

3. Resolution parameter $\gamma$:
	- Derive correlation matrix $\rho$ over all features
	- Maximum correlation: Derive maximum correlation of each feature and split them in high/low classes where the threshold gives the optimal $\gamma$
	- *Highly correlated features*:
		1. Only keep a feature $i$ if there are at least 5 other features $j$ with a correlation $\rho_{ij}\geq0.5$ (these are supposedly the highly correlated features of the later clusters)
		2. For the $M$ surviving features, derive histogram for $\rho_{ij}$ (all $M$ features $j$) and split into two classes (each distribution is expected to have one peak at high values and one at low values)
		3. Plot the derived $M$ thresholds into a histogram and take the maximum/most often selected threshold value (*Note*: this step is still a bit uncertain, as the threshold might be below 0.5 which would not be desired!)

4. Stability of clustering:
	- Run several MoSAIC analyses for fixed $\sigma$, $\gamma$
	- Derive cophenetic correlation coefficient: for a stable clustering $\gtrsim0.99$ should be reached
	- Features that jump between clusters, are assigned to the one they are more often found in (therefore number of runs needs to be large enough, $>10$)
