"""Simulation of a random experiment for advanced SLAM back-ends.

Python translation of the MATLAB function ``dataSimulationA.m``
(c) University of Toulouse - P. Danès (original MATLAB code).
"""

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon


def dataSimulationA(output_model, plot_p=0):
    """Simulate robot motion and landmark measurements.

    Parameters
    ----------
    output_model : int
        If 0, the measurement model is cartesian; otherwise, range-and-bearing.
    plot_p : int, optional
        If 1, plots an animation, otherwise does nothing.

    Returns
    -------
    N : int
        Number of time samples.
    T : ndarray, shape (1, N)
        Vector of time samples (row vector, as in MATLAB).
    M : int
        Number of landmarks.
    Z : ndarray, shape (2M, N)
        Outcomes of the measurement random process (measurements start at
        time 0; NaN entries correspond to unperceived landmarks; time is along
        the 2nd dimension).

    As this is a simulation, the following variables are also returned:

    Frobot, Brobot, CC : ndarray
        Matrices/vectors involved in the prior dynamics of the full state
        vector (this (2+2M)x1 vector being made up of absolute coordinates of
        robot + landmarks): X_{k+1} = Frobot X_k + Brobot + W_k.
        Shapes: (2, 2), (2, 1), (2, 1). CC is the center of the ideal circle.
    h : callable
        Measurement function h(var_r, var_m), taking the robot position and a
        landmark position (arrays with 2 elements) and returning a (2, 1)
        array.
    Qw_robot : ndarray, shape (2, 2)
        Covariance matrix of the (white stationary) robot dynamics noise.
    Rv_perlandmark : ndarray, shape (2, 2)
        Covariance matrix of the (white stationary) measurement noise for each
        landmark.
    X : ndarray, shape (2 + 2M, N)
        Outcomes of the hidden state random process (time is along the 2nd
        dimension; the robot is at the origin at time 0 and landmarks are
        static).
    """
    # === PARAMETERS ===
    N = 50
    deltaT = 1
    T = np.arange(N).reshape(1, N) * deltaT
    w = np.pi / 4
    M = 5  # Number of landmarks

    # Initialization
    r0 = np.array([[0.0], [0.0]])
    m0 = np.array([[-2.0], [+4.0],
                   [-4.0], [+2.0],
                   [-4.0], [-2.0],
                   [-2.0], [-4.0],
                   [+4.0], [-2.0]])

    # Prior dynamics cf. X_{k+1} = Frobot X_k + Brobot + W_k
    Frobot = np.array([[np.cos(w * deltaT), -np.sin(w * deltaT)],
                       [np.sin(w * deltaT),  np.cos(w * deltaT)]])
    CC = np.array([[-1.5], [0.0]])  # Center of ideal circle
    Brobot = (np.eye(2) - Frobot) @ CC
    Qw_robot = 0.2 ** 2 * np.eye(2)

    # Measurement model, cf. Z_k = h(X_k) + V_k
    def h1(var_r, var_m):
        var_r = np.asarray(var_r, dtype=float).reshape(2, 1)
        var_m = np.asarray(var_m, dtype=float).reshape(2, 1)
        return var_m - var_r

    if output_model == 0:
        h = h1
        Rv_perlandmark = np.diag([0.05 ** 2, 0.05 ** 2])
    else:
        def h(var_r, var_m):
            d = h1(var_r, var_m)
            # modulus and argument of dx + i*dy
            return np.vstack([np.hypot(d[0], d[1]), np.arctan2(d[1], d[0])])
        Rv_perlandmark = np.diag([0.05 ** 2, 0.02 ** 2])

    # === GENERATION OF HIDDEN STATE ===
    r = np.full((2, N), np.nan)
    # MATLAB's chol(Q)' is the lower Cholesky factor, as returned by NumPy
    Wrobot = np.linalg.cholesky(Qw_robot) @ np.random.randn(2, N)
    r[:, 0] = r0[:, 0]
    for k in range(1, N):
        r[:, k] = Frobot @ r[:, k - 1] + Brobot[:, 0] + Wrobot[:, k - 1]

    m = np.tile(m0, (1, N))  # static landmarks

    X = np.vstack([r, m])

    # === GENERATION OF NOISE-FREE MEASUREMENTS ===
    Zcart = np.full((2 * M, N), np.nan)
    Z = np.full((2 * M, N), np.nan)

    for k in range(N):
        for l in range(M):
            sl = slice(2 * l, 2 * l + 2)
            Zcart[sl, k] = h1(r[:, k], m[sl, k])[:, 0]
            Z[sl, k] = h(r[:, k], m[sl, k])[:, 0]

    # === FIELD OF VIEW + NOISY MEASUREMENTS ===
    in_fov = np.full((2 * M, N), np.nan)
    V = np.kron(np.eye(M), np.linalg.cholesky(Rv_perlandmark)) @ np.random.randn(2 * M, N)
    for k in range(N):
        # Column l = relative cartesian position of landmark l w.r.t. the robot
        # (column-major reshape, as in MATLAB)
        mat_Z = Zcart[:, k].reshape(2, M, order="F")
        OR = r[:, k] - CC[:, 0]
        mat_OR = np.tile(OR.reshape(2, 1), (1, M))
        mat_OR_orth = np.tile(np.array([[-OR[1]], [OR[0]]]), (1, M))
        # Landmark l is visible if both scalar products are >= 0
        visible = np.logical_and(np.sum(mat_Z * mat_OR, axis=0) >= 0,
                                 np.sum(mat_Z * mat_OR_orth, axis=0) >= 0)
        # 1 if visible, NaN otherwise (same value for both coordinates)
        in_fov[:, k] = np.where(np.repeat(visible, 2), 1.0, np.nan)
        Z[:, k] = in_fov[:, k] * (Z[:, k] + V[:, k])

    # === ANIMATION ===
    if plot_p == 1:
        fig, ax = plt.subplots(num=1)
        for k in range(N):
            ax.clear()
            ax.plot(CC[0, 0], CC[1, 0], "*k")
            ax.grid(True)
            ax.set_aspect("equal")
            ax.set_xlim(-5, 5)
            ax.set_ylim(-5, 5)
            ax.set_title("GROUND TRUTH (STATE SPACE)")

            ax.plot(X[0, k], X[1, k], "o", markeredgecolor="none", markerfacecolor="b")
            k0 = max(k - 15, 0)
            ax.plot(X[0, k0:k + 1], X[1, k0:k + 1], "--b")

            # Visibility half-plane/domain, drawn as a translucent triangle
            visib_domain = np.array(
                [[X[0, k], X[0, k] + 10 * (X[0, k] - CC[0, 0]), X[0, k] - 100 * (X[1, k] - CC[1, 0])],
                 [X[1, k], X[1, k] + 10 * (X[1, k] - CC[1, 0]), X[1, k] + 100 * (X[0, k] - CC[0, 0])]])
            ax.add_patch(Polygon(visib_domain.T, closed=True, facecolor="c",
                                 edgecolor="none", alpha=0.1))

            for l in range(M):
                mx_l = X[2 + 2 * l, k]
                my_l = X[3 + 2 * l, k]
                if not np.isnan(in_fov[2 * l, k]):
                    color = "g"
                    ax.plot([-5, 5], [X[1, k], X[1, k]], "--", color=(0.5, 0.5, 0.5), linewidth=0.5)
                    ax.plot([X[0, k], X[0, k]], [-5, 5], "--", color=(0.5, 0.5, 0.5), linewidth=0.5)
                    ax.plot([mx_l, mx_l], [X[1, k], my_l], ":m", linewidth=0.5)
                    ax.text(mx_l, X[1, k] - 0.2, r"$(u^1-u^R)_{%d}$" % (l + 1))
                    ax.plot([mx_l, X[0, k]], [my_l, my_l], ":m", linewidth=0.5)
                    ax.text(X[0, k] - 0.8, my_l, r"$(v^1-v^R)_{%d}$" % (l + 1))
                else:
                    color = "r"
                ax.plot(mx_l, my_l, "s", markeredgecolor="k", markerfacecolor=color)
                ax.text(mx_l + 0.3, my_l, "Amer %d" % (l + 1))

            fig.canvas.draw_idle()
            plt.pause(deltaT)

    return N, T, M, Z, Frobot, Brobot, CC, h, Qw_robot, Rv_perlandmark, X


if __name__ == "__main__":
    # Demo: cartesian model with animation (use output_model=1 for range-and-bearing)
    dataSimulationA(0, 1)
    plt.show()
