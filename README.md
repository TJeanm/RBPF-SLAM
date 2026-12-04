# RBPF-SLAM

A Python implementation of landmark-based 2D SLAM using a Rao-Blackwellized Particle Filter (RBPF), following the FastSLAM approach. The robot's position is estimated with a particle filter, while each particle maintains its own map of Gaussian landmark estimates.

Developed as part of the final-year robotics and AI engineering curriculum at UPSSITECH, University of Toulouse.

![Temporal evolution of the Cartesian RBPF](assets/cartesian_slam.gif)

## Method

The simulated robot follows a noisy circular motion in a static environment containing five landmarks. The estimator receives relative observations of visible landmarks, with known data association. Two observation models are supported:

- **Cartesian:** relative x/y coordinates, using a linear Kalman filter (KF).
- **Range and bearing:** distance and angle, using an Extended Kalman Filter (EKF).

At each time step, particles are propagated using the motion prior. Newly observed landmarks are initialized, while repeated observations are used to weight particles and update their maps. Weights are normalized in log space, and systematic resampling is triggered when the effective sample size (ESS) falls below half the particle count.

Robot and map estimates are computed as weighted posterior means (MMSE). Map covariance accounts for both the uncertainty within each particle's map and the dispersion between maps, including cross-landmark correlations. Ground truth is used only for evaluation and visualization.

## Getting started

Requires Python 3, NumPy and Matplotlib (Pillow is used for GIF export).

```bash
python -m pip install -r requirements.txt
python main.py
```

```bash
python main.py --model polar                # Range-and-bearing model
python main.py --particles 1000 --seed 10   # Change experiment parameters
python main.py --animate --fps 2            # Slow temporal visualization
python main.py --save-gif assets/cartesian_slam.gif --no-show
```

The default experiment uses 500 particles, 50 time steps, simulation seed 42 and filter seed 43. The script prints error metrics and displays the trajectory, map and filter diagnostics. Use `--no-show` to run without interactive figures.

## Results

### Observation models

Results for 500 particles with the default seeds. Both models estimate all five landmarks.

| Metric | Cartesian (KF) | Range and bearing (EKF) |
| --- | ---: | ---: |
| Motion-only robot RMSE (m) | 0.5025 | 0.5025 |
| RBPF robot RMSE (m) | 0.1955 | 0.2468 |
| Final map RMSE (m) | 0.1531 | 0.1694 |
| Resampling steps | 38 | 38 |

### Influence of particle count

Cartesian observations, same simulated trajectory and measurements (seed 42).

| Particles | Robot RMSE (m) | Final map RMSE (m) | Resampling steps |
| ---: | ---: | ---: | ---: |
| 50 | 0.3086 | 0.2751 | 38 |
| 100 | 0.2426 | 0.1907 | 38 |
| 500 | 0.1955 | 0.1531 | 38 |
| 1,000 | 0.2230 | 0.1400 | 38 |
| 5,000 | 0.1924 | 0.1398 | 38 |

### Interpretation and limitations

- **Localization and mapping:** the Cartesian RBPF reduces robot RMSE by 61% compared with motion-only propagation. All five landmarks are estimated, with a final map RMSE of about 15 cm at 500 particles.
- **Particle count:** map accuracy improves as the particle count increases in this experiment, but robot accuracy is not monotonic due to finite-sample Monte Carlo variability. Increasing from 500 to 5,000 particles yields only a small additional gain here.
- **Weight degeneracy:** 38 resampling steps over 50 time steps indicate frequent weight concentration. Sampling from the motion prior without using the current observation can produce many particles with low likelihood. More particles alone do not eliminate this issue.
- **Uncertainty:** without observations, robot uncertainty grows. The displayed 99% ellipses are Gaussian moment approximations of the posterior, not guaranteed 99% coverage for a non-Gaussian particle distribution.
- **Scope:** the Cartesian model performs better in this run, but the sensor noise models differ and a single seed cannot establish general superiority. The experiment also assumes a static 2D map and known data association.

![Estimated trajectory and landmark map](assets/cartesian_slam.png)

![Robot position error and effective sample size](assets/cartesian_diagnostics.png)

## Repository structure

```text
.
├── main.py             # RBPF, KF/EKF updates, evaluation and animation
├── dataSimulationA.py  # Provided motion and measurement simulator
├── ellipse.py          # Provided Gaussian confidence ellipse utility
├── requirements.txt   # Python dependencies
├── assets/            # Example plots and animation
└── README.md
```

## Acknowledgements

The simulation and confidence ellipse utilities are based on teaching materials provided by Patrick Danès (UPSSITECH, University of Toulouse). The original MATLAB material is credited to its author. The RBPF implementation and evaluation were developed for the associated SLAM practical assignment.
