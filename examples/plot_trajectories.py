"""
===============================
Learn Time-Indexed Trajectories
===============================

We learn a GMM from multiple similar trajectories that consist of points
(t, x_1, x_2), where t is a time variable and x_1 and x_2 are 2D coordinates.
The GMM is initialized from a Bayesian GMM of sklearn to get a better fit
of the data, which is otherwise difficult in this case, where we have discrete
steps in the time dimension.

We condition the GMM on t and compare the 95 % confidence intervals of x_1
and x_2 over time between the original data and the learned GMM.
"""
print(__doc__)

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Ellipse
from sklearn.mixture import BayesianGaussianMixture
from itertools import cycle
from gmr import GMM, kmeansplusplus_initialization, covariance_initialization
from gmr.utils import check_random_state


def make_demonstrations(n_demonstrations, n_steps, sigma=0.25, mu=0.5,
                        start=np.zeros(2), goal=np.ones(2), random_state=None):
    """Generates demonstration that can be used to test imitation learning.

    Parameters
    ----------
    n_demonstrations : int
        Number of noisy demonstrations

    n_steps : int
        Number of time steps

    sigma : float, optional (default: 0.25)
        Standard deviation of noisy component

    mu : float, optional (default: 0.5)
        Mean of noisy component

    start : array, shape (2,), optional (default: 0s)
        Initial position

    goal : array, shape (2,), optional (default: 1s)
        Final position

    random_state : int
        Seed for random number generator

    Returns
    -------
    X : array, shape (n_task_dims, n_steps, n_demonstrations)
        Noisy demonstrated trajectories

    ground_truth : array, shape (n_task_dims, n_steps)
        Original trajectory
    """
    random_state = np.random.RandomState(random_state)

    X = np.empty((2, n_steps, n_demonstrations))

    # Generate ground-truth for plotting
    ground_truth = np.empty((2, n_steps))
    T = np.linspace(-0, 1, n_steps)
    ground_truth[0] = T
    ground_truth[1] = (T / 20 + 1 / (sigma * np.sqrt(2 * np.pi)) *
                       np.exp(-0.5 * ((T - mu) / sigma) ** 2))

    # Generate trajectories
    for i in range(n_demonstrations):
        noisy_sigma = sigma * random_state.normal(1.0, 0.1)
        noisy_mu = mu * random_state.normal(1.0, 0.1)
        noisy_amplitude = random_state.normal(0.3, 0.1)
        X[0, :, i] = T + noisy_amplitude * np.sin(np.pi * T)
        X[1, :, i] = T + (1 / (noisy_sigma * np.sqrt(2 * np.pi)) *
                          np.exp(-0.5 * ((T - noisy_mu) /
                                         noisy_sigma) ** 2))

    # Spatial alignment
    current_start = ground_truth[:, 0]
    current_goal = ground_truth[:, -1]
    current_amplitude = current_goal - current_start
    amplitude = goal - start
    ground_truth = ((ground_truth.T - current_start) * amplitude /
                    current_amplitude + start).T

    for demo_idx in range(n_demonstrations):
        current_start = X[:, 0, demo_idx]
        current_goal = X[:, -1, demo_idx]
        current_amplitude = current_goal - current_start
        X[:, :, demo_idx] = ((X[:, :, demo_idx].T - current_start) *
                             amplitude / current_amplitude + start).T

    return X, ground_truth


plot_covariances = True
X, _ = make_demonstrations(
    n_demonstrations=10, n_steps=50, goal=np.array([1., 2.]),
    random_state=0)
X = X.transpose(2, 1, 0)
expected_mean = X.mean(axis=0)
expected_std = X.std(axis=0)

n_demonstrations, n_steps, n_task_dims = X.shape
X_train = np.empty((n_demonstrations, n_steps, n_task_dims + 1))
X_train[:, :, 1:] = X
t = np.linspace(0, 1, n_steps)
X_train[:, :, 0] = t
X_train = X_train.reshape(n_demonstrations * n_steps, n_task_dims + 1)

random_state = check_random_state(0)
n_components = 4
initial_means = kmeansplusplus_initialization(X_train, n_components, random_state)
initial_covs = covariance_initialization(X_train, n_components)
bgmm = BayesianGaussianMixture(
    n_components=n_components, max_iter=100, random_state=0).fit(X_train)
gmm = GMM(
    n_components=n_components,
    priors=bgmm.weights_,
    means=bgmm.means_,
    covariances=bgmm.covariances_,
    random_state=random_state)

fig, axes = plt.subplots(2, 2, figsize=(10, 8), sharex=True, sharey="row")
axes[0, 0].set_title("Confidence Interval from GMM")
axes[0, 1].set_title("Confidence Interval from Raw Data")

means_over_time = []
stds_over_time = []
samples_over_time = []
for step in t:
    conditional_gmm = gmm.condition([0], np.array([step]))
    conditional_mvn = conditional_gmm.to_mvn()
    means_over_time.append(conditional_mvn.mean)
    stds_over_time.append(np.sqrt(np.diag(conditional_mvn.covariance)))
    samples_over_time.append(conditional_gmm.sample(100))
means_over_time = np.array(means_over_time)
stds_over_time = np.array(stds_over_time)
samples_over_time = np.array(samples_over_time)

for d in range(n_task_dims):
    ax = axes[d, 0]
    ax.plot(t, X[:, :, d].T, c="k", alpha=0.1)
    for step, samples in zip(t, samples_over_time):
        ax.scatter(np.full(len(samples), step), samples[:, d], s=1)
    ax.plot(t, means_over_time[:, d], c="r", lw=2)
    ax.fill_between(
        t,
        means_over_time[:, d] - 1.96 * stds_over_time[:, d],
        means_over_time[:, d] + 1.96 * stds_over_time[:, d],
        color="r", alpha=0.5)

    if plot_covariances:
        colors = cycle(["r", "g", "b"])
        dims = [0, d + 1]  # marginal over (t, x_d)
        for factor in np.linspace(0.5, 4.0, 8):
            new_gmm = GMM(
                n_components=len(gmm.means), priors=gmm.priors,
                means=gmm.means[:, dims],
                covariances=gmm.covariances[:, dims][:, :, dims],
                random_state=gmm.random_state)
            for mean, (angle, width, height) in new_gmm.to_ellipses(factor):
                ell = Ellipse(xy=mean, width=width, height=height,
                              angle=np.degrees(angle))
                ell.set_alpha(0.15)
                ell.set_color(next(colors))
                ax.add_artist(ell)

    ax = axes[d, 1]
    ax.plot(t, X[:, :, d].T, c="k", alpha=0.1)
    ax.plot(t, expected_mean[:, d], c="r", lw=2)
    ax.fill_between(
        t,
        expected_mean[:, d] - 1.96 * expected_std[:, d],
        expected_mean[:, d] + 1.96 * expected_std[:, d],
        color="r", alpha=0.5)

    axes[d, 0].set_ylabel("$x_%d$" % (d + 1))
axes[1, 0].set_xlabel("$t$")
axes[1, 1].set_xlabel("$t$")

plt.show()
