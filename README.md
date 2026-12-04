# RBPF-SLAM

A Python implementation of landmark-based 2D SLAM using a Rao-Blackwellized Particle Filter (RBPF), following the FastSLAM approach. The robot's position is estimated with a particle filter, while each particle maintains an independent Gaussian estimate of every observed landmark.

This project was developed as part of the final-year robotics and AI engineering curriculum at UPSSITECH, University of Toulouse.

## Overview

The simulated robot follows a noisy circular motion in a static environment containing five landmarks. Only relative observations of visible landmarks are available to the estimator, and data association is assumed to be known.

The implementation supports two observation models:

- **Cartesian:** relative x/y coordinates, with a linear Kalman filter (KF).
- **Range and bearing:** distance and angle, with an Extended Kalman Filter (EKF).

At each time step, the filter propagates the robot particles using the motion prior, initializes newly observed landmarks, and evaluates the likelihood of repeated observations before updating the corresponding landmark estimates. Particle weights are normalized in log space, and systematic resampling is triggered when the effective sample size falls below half the particle count.

The robot and map estimates are computed as weighted posterior means (MMSE). Map uncertainty includes both the individual landmark covariances and the dispersion between particle maps, including cross-landmark covariances. Ground truth is used only for evaluation.

## Getting started

Requirements: Python 3, NumPy and Matplotlib.

```bash
python -m pip install -r requirements.txt
python main.py
```

Run the range-and-bearing model or change the experiment parameters:

```bash
python main.py --model polar
python main.py --particles 1000 --seed 10
python main.py --no-show
```

The default experiment uses 500 particles, 50 time steps and simulation seed 42. The particle filter uses seed 43. The script prints error metrics and displays the estimated trajectory, map, uncertainty ellipses, localization error and effective sample size. Use `--no-show` to run without displaying figures.

## Results

The following results were obtained with the default particle count and simulation seed. Both models estimate all five landmarks.

| Metric | Cartesian (KF) | Range and bearing (EKF) |
| --- | ---: | ---: |
| Motion-only robot RMSE | 0.5025 m | 0.5025 m |
| RBPF robot RMSE | 0.1955 m | 0.2468 m |
| Final map RMSE | 0.1531 m | 0.1694 m |
| Resampling steps | 38 | 38 |

In this experiment, the Cartesian RBPF reduces robot position RMSE by approximately 61% compared with the motion-only baseline. These figures describe a single simulated run and are not a general comparison of the two measurement models.

![Estimated trajectory and landmark map](assets/cartesian_slam.png)

![Robot position error and effective sample size](assets/cartesian_diagnostics.png)

The plots show the Cartesian experiment. The 99% ellipses represent Gaussian moment approximations of the estimated uncertainty. Plot labels in these exported figures are translated into English.

## Repository structure

```text
.
├── main.py             # RBPF, KF/EKF updates, evaluation and plots
├── dataSimulationA.py  # Provided simulation of motion and measurements
├── ellipse.py          # Provided Gaussian confidence ellipse utility
├── requirements.txt   # Python dependencies
├── assets/            # Example results
└── README.md
```

## Acknowledgements

The simulation and confidence ellipse utilities are based on teaching materials provided by Patrick Danès (UPSSITECH, University of Toulouse). The original MATLAB material is credited to its author. The RBPF implementation and evaluation were developed for the associated SLAM practical assignment.
