# Mobile Robotics Filters

This portfolio project demonstrates the implementation and comparison of **Kalman Filters** and **Particle Filters** for state estimation and tracking in mobile robotics. The project simulates ball trajectory tracking with noisy observations and missing data, showcasing how these filtering techniques handle real-world sensor uncertainties.

## Project Overview

This project focuses on two fundamental filtering techniques used in robotics and autonomous systems:

1. **Kalman Filter** - An optimal linear filter for state estimation with Gaussian noise
2. **Particle Filter** - A non-parametric Bayesian filtering method for non-linear systems

Both filters are tested on a simulated ball trajectory problem where observations contain noise and occasional missing data (dropouts).

## Project Structure

```
Mobile_Robotics_filters/
├── kalman_filter_main.ipynb      # Kalman Filter implementation and visualization
├── particle_filter_main.ipynb     # Particle Filter implementation and visualization
├── kalman_helper.py              # Helper functions for Kalman Filter
├── paticle_helper.py             # Helper functions for Particle Filter
└── ReadMe.md
```

## Features

### Kalman Filter Module (`kalman_helper.py` & `kalman_filter_main.ipynb`)

- **Ball Trajectory Simulation**: Simulates projectile motion physics
- **Noisy Observation Generation**: Adds Gaussian noise to true positions with configurable dropout intervals
- **Kalman Filter Implementation**:
  - Predict step using kinematic model
  - Update step with noisy measurements
  - Handles missing observations gracefully
- **Visualization**: Compares true, observed, and estimated trajectories

### Particle Filter Module (`paticle_helper.py` & `particle_filter_main.ipynb`)

- **Multi-object Tracking**: Tracks multiple ball trajectories simultaneously
- **Particle-based State Estimation**: Represents belief as a collection of particles
- **Resampling Strategy**: Implements importance resampling to avoid particle degeneracy
- **Robust Observation Handling**: Manages missing data in measurements
- **Interactive Visualization**: Plots particle clouds and estimated states

## Key Algorithms

### Kalman Filter

The Kalman Filter equations used:

**Predict:**

- $\hat{x}_{k|k-1} = F\hat{x}_{k-1|k-1}$
- $P_{k|k-1} = FP_{k-1|k-1}F^T + Q$

**Update:**

- $K_k = P_{k|k-1}H^T(HP_{k|k-1}H^T + R)^{-1}$
- $\hat{x}_{k|k} = \hat{x}_{k|k-1} + K_k(z_k - H\hat{x}_{k|k-1})$
- $P_{k|k} = (I - K_kH)P_{k|k-1}$

### Particle Filter

1. **Prediction**: Sample new particles from motion model
2. **Weighting**: Assign weights based on observation likelihood
3. **Resampling**: Eliminate low-weight particles, duplicate high-weight ones
4. **Estimation**: Compute weighted mean of particle positions

## Requirements

- Python 3.x
- NumPy
- Matplotlib
- Jupyter Notebook

## Installation

1. Clone the repository:

```bash
git clone <repository-url>
cd Mobile_Robotics_filters
```

2. Install dependencies:

```bash
pip install numpy matplotlib jupyter
```

3. Run the notebooks:

```bash
jupyter notebook kalman_filter_main.ipynb
jupyter notebook particle_filter_main.ipynb
```

### Particle Filter Example

```python
from paticle_helper import *

# Initialize particle filter
pf = ParticleFilter(
    num_particles=10000,
    process_noise_std=0.01,
    observation_noise_std=0.3,
    init_state=initial_state
)

# Run particle filter
for t in range(len(observations)):
    pf.resample()
    pf.predict(time_step)
    pf.update(observations[t])
    estimated_state = pf.estimate()
```

## Simulation Parameters

### Default Configuration

- **Initial Height**: 0 m
- **Launch Speed**: 25 m/s (Kalman), 20-30 m/s (Particle Filter)
- **Launch Angle**: 30° (Kalman), 45-60° (Particle Filter)
- **Time Step**: 0.01 s
- **Observation Noise Std**: 0.3-0.4 m
- **Process Noise Std**: 0.01 m/s²
- **Number of Particles**: 10,000

### Dropout Configuration

- **Dropout Interval**: Data points marked as NaN at specified intervals to simulate sensor failures

## Results

The project demonstrates:

- **Kalman Filter**: Excellent performance with linear motion models and Gaussian noise
- **Particle Filter**: Superior performance in non-linear scenarios and multi-modal distributions
- **Robustness**: Both filters handle missing observations and measurement noise effectively
- **Trade-offs**: Computational cost vs. accuracy comparisons

## Visualizations

Each notebook generates the following plots:

1. True ball trajectory
2. True vs. observed trajectory (with noise and missing data)
3. True vs. observed vs. estimated trajectory (filtering results)
4. Particle cloud visualization (Particle Filter)

## Future Enhancements

- Implement Extended Kalman Filter (EKF) for non-linear systems
- Add Unscented Kalman Filter (UKF) implementation
- Compare filter performance metrics (RMSE, MAE)
- Real-time visualization with pygame integration
- Multi-object tracking with data association
- Parameter optimization and tuning
