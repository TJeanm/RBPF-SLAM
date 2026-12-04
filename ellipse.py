"""Plot the 99% confidence ellipse of a 2D Gaussian random variable.

Python translation of the MATLAB function ``ellipse.m``.
"""

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon


def ellipse(mx, Px, color="b", ax=None):
    """Draw the ellipse containing 99% of the realizations of a 2D Gaussian.

    Parameters
    ----------
    mx : array_like, shape (2,) or (2, 1)
        Mean of the Gaussian random variable.
    Px : array_like, shape (2, 2)
        Covariance matrix of the Gaussian random variable.
    color : str, optional
        Any matplotlib color ('b', 'g', 'r', 'm', ...). Default is 'b'.
    ax : matplotlib.axes.Axes, optional
        Axes to draw on. Defaults to the current axes (``plt.gca()``).

    Returns
    -------
    h : matplotlib.patches.Polygon
        Handle of the filled patch that was added to the axes.
    """
    if ax is None:
        ax = plt.gca()

    k = 9.21
    # cf. sqrt(k)=1: 39.4%, sqrt(k)=2: 86.5%, sqrt(k)=2.447: 95%, sqrt(k)=3: 98.9%

    mx = np.asarray(mx, dtype=float).reshape(2, 1)
    Px = np.asarray(Px, dtype=float).reshape(2, 2)
    Px = (Px + Px.T) / 2  # enforce symmetry

    # Eigen-decomposition (eigenvalues in ascending order, like MATLAB's eig
    # on a symmetric matrix). Tiny negative eigenvalues due to round-off are
    # clipped to zero to avoid NaNs.
    D, V = np.linalg.eigh(Px)
    D = np.maximum(D, 0.0)

    t = np.arange(0, 2 * np.pi + 0.1, 0.1)

    xx = np.vstack([np.sqrt(k * D[0]) * np.cos(t),
                    np.sqrt(k * D[1]) * np.sin(t)])

    X = V @ xx + mx  # broadcasts mx over all the columns

    h = Polygon(X.T, closed=True, facecolor=color, edgecolor="none", alpha=0.2)
    ax.add_patch(h)
    ax.autoscale_view()
    return h


if __name__ == "__main__":
    # Small demo
    fig, ax = plt.subplots()
    ellipse([1.0, 2.0], [[2.0, 0.8], [0.8, 1.0]], "m", ax=ax)
    ax.plot(1.0, 2.0, "k*")
    ax.set_aspect("equal")
    ax.grid(True)
    plt.show()
