import argparse
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from dataSimulationA import dataSimulationA
from ellipse import ellipse


def wrap_angle(angle):
    return (angle + np.pi) % (2 * np.pi) - np.pi


def initialize_landmark(z, particles, Rv, model):
    """Première observation : inversion du modèle de mesure."""
    if model == 0:
        return particles + z, Rv.copy()

    d, theta = z
    c, s = np.cos(theta), np.sin(theta)
    G = np.array([[c, -d * s], [s, d * c]])
    return particles + d * np.array([c, s]), G @ Rv @ G.T


def measurement_prediction(particles, means, model):
    """Mesure prédite et jacobienne par rapport au landmark."""
    delta = means - particles
    if model == 0:
        return delta, np.broadcast_to(np.eye(2), (len(particles), 2, 2))

    dx, dy = delta.T
    d2 = np.maximum(dx**2 + dy**2, 1e-12)
    d = np.sqrt(d2)
    z_pred = np.column_stack((d, np.arctan2(dy, dx)))
    H = np.empty((len(particles), 2, 2))
    H[:, 0, 0], H[:, 0, 1] = dx / d, dy / d
    H[:, 1, 0], H[:, 1, 1] = -dy / d2, dx / d2
    return z_pred, H


def systematic_resampling(weights, rng):
    Np = len(weights)
    positions = (rng.random() + np.arange(Np)) / Np
    cumulative = np.cumsum(weights)
    cumulative[-1] = 1.0
    return np.searchsorted(cumulative, positions, side='right')


def run_rbpf(Z, Frobot, Brobot, Qw, Rv, Np=500, seed=43, model=0,
             history=None):
    """RBPF : aucune utilisation de la vérité terrain X."""
    M, N = Z.shape[0] // 2, Z.shape[1]
    rng = np.random.default_rng(seed)

    # 1. Initialisation
    particles = np.zeros((Np, 2))
    weights = np.full(Np, 1 / Np)
    log_weights = np.full(Np, -np.log(Np))
    landmark_means = np.full((Np, M, 2), np.nan)
    landmark_covs = np.full((Np, M, 2, 2), np.nan)
    # Même liste de landmarks observés pour toutes les particules.
    initialized = np.zeros(M, dtype=bool)

    robot_means = np.zeros((N, 2))
    robot_covs = np.zeros((N, 2, 2))
    map_means = np.full((N, M, 2), np.nan)
    map_covs = np.full((N, 2 * M, 2 * M), np.nan)
    effective_sizes = np.zeros(N)
    resampled = np.zeros(N, dtype=bool)

    # Historique optionnel, uniquement pour la visualisation.
    if history is not None:
        history['particles'] = np.empty((N, Np, 2))
        history['weights'] = np.empty((N, Np))

    for k in range(N):
        # 2. PF importance sampling : q = p(r_k | r_{k-1}).
        if k > 0:
            noise = rng.multivariate_normal(np.zeros(2), Qw, size=Np)
            particles = particles @ Frobot.T + Brobot.ravel() + noise

        # 3. KF time update : rien à faire, les landmarks sont statiques.
        for j in range(M):
            z = Z[2*j:2*j+2, k]

            # Cas 1 et 3 : landmark non visible, aucune modification.
            if not np.isfinite(z).all():
                continue

            # Cas 2 : première observation, initialisation du landmark.
            if not initialized[j]:
                landmark_means[:, j], landmark_covs[:, j] = (
                    initialize_landmark(z, particles, Rv, model)
                )
                initialized[j] = True
                # Prior diffus : pas de pondération avec cette première mesure.
                continue

            # Cas 4 : landmark connu et de nouveau observé.
            means = landmark_means[:, j]
            P = landmark_covs[:, j]
            z_pred, H = measurement_prediction(particles, means, model)
            innovation = z - z_pred
            if model != 0:
                innovation[:, 1] = wrap_angle(innovation[:, 1])

            Ht = H.swapaxes(-1, -2)
            S = H @ P @ Ht + Rv

            # 4. PF weighting : vraisemblance AVANT correction de Kalman.
            # log N(z ; z_pred, S), calculé pour toutes les particules.
            v = np.linalg.solve(S, innovation[..., None])[..., 0]
            mahalanobis = np.sum(innovation * v, axis=1)
            sign, logdet = np.linalg.slogdet(S)
            if np.any(sign <= 0):
                raise ValueError('Covariance innovation non définie positive')
            log_weights += -0.5 * (2*np.log(2*np.pi) + logdet + mahalanobis)

            # 5. KF measurement update : K = P H^T S^(-1).
            K = np.linalg.solve(S, H @ P).swapaxes(-1, -2)
            landmark_means[:, j] = means + (K @ innovation[..., None])[..., 0]
            # Forme de Joseph, équivalente à P - K H P et plus stable.
            A = np.eye(2) - K @ H
            P_new = A @ P @ A.swapaxes(-1, -2) + K @ Rv @ K.swapaxes(-1, -2)
            landmark_covs[:, j] = (P_new + P_new.swapaxes(-1, -2)) / 2

        # Normalisation stable des poids (évite les produits trop petits).
        log_weights -= np.max(log_weights)
        log_weights -= np.log(np.exp(log_weights).sum())
        weights = np.exp(log_weights)

        # 6. Estimation MMSE du robot (question 6a et 6b).
        robot_means[k] = weights @ particles
        diff = particles - robot_means[k]
        robot_covs[k] = diff.T @ (weights[:, None] * diff)

        # Estimation de la carte et covariance complète (question 6c et 6d).
        known = np.flatnonzero(initialized)
        if known.size:
            means = landmark_means[:, known].reshape(Np, -1)
            mean = weights @ means
            map_means[k, known] = mean.reshape(-1, 2)

            # Dispersion entre les cartes des particules, y compris les
            # corrélations entre landmarks.
            diff = means - mean
            cov = diff.T @ (weights[:, None] * diff)

            # Covariances internes : blocs diagonaux 2x2.
            for b, j in enumerate(known):
                sl = slice(2*b, 2*b+2)
                cov[sl, sl] += np.sum(weights[:, None, None] * landmark_covs[:, j], axis=0)

            ids = (2 * known[:, None] + np.arange(2)).ravel()
            map_covs[k][np.ix_(ids, ids)] = cov

        # 7. Rééchantillonnage, après les estimations de la question 6.
        effective_sizes[k] = 1 / np.sum(weights**2)
        # Enregistrer la distribution a posteriori AVANT rééchantillonnage,
        # au même instant que le MMSE, les covariances et N_eff.
        if history is not None:
            history['particles'][k] = particles
            history['weights'][k] = weights
        if k == N - 1:
            final_particles, final_weights = particles.copy(), weights.copy()
        if effective_sizes[k] < Np / 2:
            indices = systematic_resampling(weights, rng)
            particles = particles[indices].copy()
            landmark_means = landmark_means[indices].copy()
            landmark_covs = landmark_covs[indices].copy()
            weights.fill(1 / Np)
            log_weights.fill(-np.log(Np))
            resampled[k] = True

    return (robot_means, robot_covs, map_means, map_covs,
            effective_sizes, resampled, final_particles, final_weights)


def create_animation(T, Z, robot_true, odometry, map_true, robot_means,
                     robot_covs, map_means, map_covs, neff, resampled,
                     history, model_name, fps=5):
    """Animation de la distribution a posteriori, avant rééchantillonnage."""
    from matplotlib.animation import FuncAnimation

    t = T.ravel()
    N, Np, _ = history['particles'].shape
    M = len(map_true)
    visible = np.isfinite(Z.reshape(M, 2, N)).all(axis=1).T

    fig, ax = plt.subplots(figsize=(8, 8))
    fig.subplots_adjust(left=.10, right=.97, bottom=.20, top=.83)
    fig.suptitle(f'RBPF-SLAM | {model_name} | {Np} particles', fontsize=14, y=.98)
    status = fig.text(.5, .91, '', ha='center', va='center', fontsize=10)

    # Limites fixes sur toute la simulation, ellipses comprises.
    robot_extent = np.sqrt(9.21 * np.maximum(
        np.diagonal(robot_covs, axis1=1, axis2=2), 0))
    map_extent = np.sqrt(9.21 * np.maximum(
        np.diagonal(map_covs, axis1=1, axis2=2), 0)).reshape(N, M, 2)
    points = np.vstack((robot_true, odometry, map_true,
                        history['particles'].reshape(-1, 2),
                        robot_means - robot_extent, robot_means + robot_extent,
                        (map_means - map_extent).reshape(-1, 2),
                        (map_means + map_extent).reshape(-1, 2)))
    points = points[np.isfinite(points).all(axis=1)]
    lower, upper = points.min(axis=0) - .45, points.max(axis=0) + .45

    def update(k):
        ax.clear()
        ax.set(xlim=(lower[0], upper[0]), ylim=(lower[1], upper[1]),
               xlabel='x (m)', ylabel='y (m)', aspect='equal')
        ax.grid(True, alpha=.3)

        # Trajectoires jusqu'à l'instant courant, sans information future.
        ax.plot(*robot_true[:k+1].T, 'k--', lw=1.3, label='Ground truth trajectory')
        ax.plot(*odometry[:k+1].T, color='gray', ls=':', lw=1.5, label='Motion only')
        ax.plot(*robot_means[:k+1].T, color='b', lw=1.6, label='MMSE trajectory')
        weights = history['weights'][k]
        # La taille représente le poids relatif à la meilleure particule.
        ax.scatter(*history['particles'][k].T, s=4 + 30*weights/weights.max(),
                   color='b', alpha=.18, label='Posterior particles', zorder=2)
        ellipse(robot_means[k], robot_covs[k], color='b', ax=ax)
        ax.scatter(*robot_means[k], color='b', marker='x', s=65, zorder=5)
        ax.scatter(*robot_true[k], color='k', marker='x', s=65, zorder=5)

        ax.scatter(*map_true.T, marker='s', facecolors='none', edgecolors='k',
                   label='Ground truth landmarks', zorder=4)
        known = np.isfinite(map_means[k]).all(axis=1)
        ax.scatter(*map_means[k, known].T, marker='x', color='g', s=65,
                   label='Estimated landmarks', zorder=5)
        for j in np.flatnonzero(known):
            sl = slice(2*j, 2*j+2)
            ellipse(map_means[k, j], map_covs[k, sl, sl], color='g', ax=ax)
        # Un cercle orange signale les landmarks observés à cet instant.
        ax.scatter(*map_true[visible[k]].T, s=115, facecolors='none',
                   edgecolors='darkorange', linewidths=1.5,
                   label='Currently observed', zorder=4)
        for j in range(M):
            ax.annotate(f'A{j+1}', map_true[j], xytext=(5, 6),
                        textcoords='offset points')
        ax.legend(loc='upper center', bbox_to_anchor=(.5, -.13),
                  ncol=2, fontsize=9, frameon=False)

        action = 'YES' if resampled[k] else 'NO'
        status.set_text(f'Time: {t[k]:g} s  |  Step: {k+1}/{N}  |  '
                        f'Landmarks initialized: {known.sum()}/{M}\n'
                        f'Observed: {visible[k].sum()}  |  '
                        f'ESS: {neff[k]:.1f}/{Np}  |  Resampling: {action}')
        status.set_color('darkred' if resampled[k] else 'black')

    update(0)
    return FuncAnimation(fig, update, frames=N, interval=1000/fps,
                         repeat=True, blit=False)


def main():
    parser = argparse.ArgumentParser(description='RBPF landmark SLAM')
    parser.add_argument('--model', choices=['cartesian', 'polar'], default='cartesian')
    parser.add_argument('--particles', type=int, default=500)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--no-show', action='store_true')
    parser.add_argument('--animate', action='store_true',
                        help='Show the time evolution of the SLAM filter')
    parser.add_argument('--save-gif', type=Path, metavar='PATH',
                        help='Export the SLAM animation as a GIF')
    parser.add_argument('--fps', type=int, default=5,
                        help='Animation frames per second (default: 5)')
    args = parser.parse_args()
    if args.particles < 1:
        parser.error('--particles doit être positif')

    if args.fps < 1:
        parser.error('--fps must be positive')
    if args.save_gif is not None and args.save_gif.suffix.lower() != '.gif':
        parser.error('--save-gif requires a .gif path')

    if args.animate and args.no_show and args.save_gif is None:
        parser.error('--animate with --no-show requires --save-gif')

    history = {} if args.animate or args.save_gif is not None else None
    model = int(args.model == 'polar')
    np.random.seed(args.seed)
    N, T, M, Z, Frobot, Brobot, CC, h, Qw, Rv, X = dataSimulationA(model, 0)
    (robot_means, robot_covs, map_means, map_covs, neff, resampled,
     particles, weights) = run_rbpf(Z, Frobot, Brobot, Qw, Rv,
                                    args.particles, args.seed + 1, model, history=history)

    # Vérité terrain X : utilisée uniquement ici, pour l'évaluation.
    robot_true = X[:2].T
    map_true = X[2:, -1].reshape(M, 2)
    known = np.isfinite(map_means[-1]).all(axis=1)
    odometry = np.zeros_like(robot_means)
    for k in range(1, N):
        odometry[k] = Frobot @ odometry[k-1] + Brobot.ravel()

    robot_error = np.linalg.norm(robot_means - robot_true, axis=1)
    odometry_error = np.linalg.norm(odometry - robot_true, axis=1)
    map_error = np.linalg.norm(map_means[-1, known] - map_true[known], axis=1)
    print(f'Modèle : {args.model} | Particules : {args.particles}')
    print(f'RMSE robot sans correction : {np.sqrt(np.mean(odometry_error**2)):.4f} m')
    print(f'RMSE robot RBPF : {np.sqrt(np.mean(robot_error**2)):.4f} m')
    print(f'RMSE carte finale : {np.sqrt(np.mean(map_error**2)):.4f} m' if known.any()
          else 'RMSE carte finale : indisponible')
    print(f'Landmarks initialisés : {known.sum()}/{M}')
    print(f'Rééchantillonnages : {resampled.sum()}')

    # Trajectoire et carte finale, ellipses à 99 % (approximation gaussienne).
    fig, ax = plt.subplots(figsize=(8, 7))
    ax.plot(*robot_true.T, 'k--', label='Ground truth trajectory')
    ax.plot(*odometry.T, color='gray', linestyle=':', label='Motion only')
    ax.plot(*robot_means.T, 'b-', label='MMSE trajectory')
    ax.scatter(*particles.T, s=5 + 1500 * weights, color='b', alpha=.15,
               label='Final particles')
    ellipse(robot_means[-1], robot_covs[-1], color='b', ax=ax)
    ax.scatter(*robot_means[-1], color='b', marker='x', s=70)
    ax.scatter(*robot_true[-1], color='k', marker='x', s=70)
    ax.scatter(*map_true.T, marker='s', facecolors='none', edgecolors='k',
               label='Ground truth landmarks')
    ax.scatter(*map_means[-1, known].T, marker='x', color='g', s=65,
               label='Estimated landmarks')
    for j in np.flatnonzero(known):
        sl = slice(2*j, 2*j+2)
        ellipse(map_means[-1, j], map_covs[-1, sl, sl], color='g', ax=ax)
        ax.annotate(f'A{j+1}', map_true[j], xytext=(5, 6), textcoords='offset points')
    ax.set(title=f'RBPF — {args.model}', xlabel='x (m)', ylabel='y (m)', aspect='equal')
    ax.grid(True)
    ax.legend(loc='best')
    fig.tight_layout()

    fig2, (ax1, ax2) = plt.subplots(2, 1, figsize=(9, 6), sharex=True)
    t = T.ravel()
    ax1.plot(t, odometry_error, color='gray', label='Motion only')
    ax1.plot(t, robot_error, 'b-', label='RBPF')
    ax1.set_ylabel('Robot position error (m)')
    ax1.grid(True)
    ax1.legend()
    ax2.plot(t, neff, label='Effective sample size')
    ax2.axhline(args.particles/2, linestyle='--', color='gray', label='Resampling threshold')
    ax2.scatter(t[resampled], neff[resampled], color='r', s=20, label='Resampling')
    ax2.set(xlabel='Time (s)', ylabel='Effective sample size')
    ax2.grid(True)
    ax2.legend()
    fig2.tight_layout()
    animation = None  # Garder une référence pendant l'affichage.
    if history is not None:
        animation = create_animation(T, Z, robot_true, odometry, map_true,
                                     robot_means, robot_covs, map_means, map_covs,
                                     neff, resampled, history, args.model, args.fps)
        if args.save_gif is not None:
            from matplotlib.animation import PillowWriter
            args.save_gif.parent.mkdir(parents=True, exist_ok=True)
            animation.save(args.save_gif, writer=PillowWriter(fps=args.fps), dpi=90)
            print(f'Animation saved: {args.save_gif}')
    if not args.no_show:
        plt.show()
    else:
        plt.close('all')


if __name__ == '__main__':
    main()
