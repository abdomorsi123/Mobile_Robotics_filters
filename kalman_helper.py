import numpy as np


def simulate_ball_trajectory(initial_height, launch_speed, launch_angle, time_step=0.05, total_time=100):
    """
    Simulates the trajectory of a ball launched from a given height with a specified speed and angle.

    Parameters:
        initial_height (float): The initial height from which the ball is launched (in meters).
        launch_speed (float): The speed at which the ball is launched (in meters per second).
        launch_angle (float): The angle at which the ball is launched (in degrees).
        time_step (float): The time interval between calculations (in seconds). Default is 0.1 seconds.
        total_time (float): The total duration for which the simulation runs (in seconds). Default is 100 seconds.

    Returns:
        An array of tuples where each tuple contains the x and y coordinates of the ball's position at each time step.
    """
    # Define the acceleration due to gravity (m/s^2)
    g = 9.81

    # Convert the launch angle from degrees to radians for calculation
    launch_angle_rad = np.radians(launch_angle)

    # Calculate the initial velocity components in the x and y directions
    vx = launch_speed * np.cos(launch_angle_rad)
    vy = launch_speed * np.sin(launch_angle_rad)

    # Generate an array of time points from 0 to total_time with intervals of time_step
    time_points = np.arange(0, total_time, time_step)

    # Initialize an empty list to store the positions of the ball
    positions = []

    # Loop over each time point to calculate the ball's position
    for t in time_points:
        # Calculate the x position at time t
        x = vx * t
        
        # Calculate the y position at time t
        y = initial_height + vy * t - 0.5 * g * t**2
        
        # Check if the ball has hit the ground (y < 0)
        if y < 0:
            # If the ball has hit the ground, stop the simulation
            break
        
        # Append the current (x, y) position to the positions list
        positions.append((x, y))

    # Convert the positions list to a numpy array before returning
    return np.array(positions)

def simulate_observations(true_positions, observation_noise_std, num_drop_out_interval=0):
    """
    Simulates noisy observations of true positions and introduces missing data at specified intervals.

    Parameters:
        true_positions (numpy.ndarray): The true positions of the object (array of shape (n, 2) for 2D positions).
        observation_noise_std (float): The standard deviation of the Gaussian noise added to the true positions.
        num_drop_out_interval (int): The interval number at which the data will be replaced with NaNs. Default is 0 (no dropout).

    Returns:
        An array of positions with added Gaussian noise and NaNs introduced at the specified interval.
    """
    # Add Gaussian noise to the true positions
    noisy_positions = true_positions + np.random.normal(0, observation_noise_std, true_positions.shape)
    
    
    # Calculate the range for the intervals where data will be replaced with NaNs
    intervals_range = len(noisy_positions) // 5
    
    f = (num_drop_out_interval - 1) * intervals_range   # Start index for the dropout interval
    l = num_drop_out_interval * intervals_range         # End index for the dropout interval

    # Replace the specified interval with NaNs to simulate dropout
    noisy_positions[f: l] = np.nan
    
    # Return the noisy positions with the introduced NaNs
    return noisy_positions

class KalmanFilter:
    def __init__(self, dt, std_acc, std_meas):
        """
        Initializes the Kalman Filter with the given parameters.

        Parameters:
            dt (float): Time step between measurements.
            u (numpy.ndarray): Control input vector (acceleration).
            std_acc (float): Standard deviation of the process noise (acceleration noise).
            std_meas (float): Standard deviation of the measurement noise.
        """
        self.dt = dt                # Time step
        self.std_acc = std_acc      # Standard deviation of the acceleration noise
        self.std_meas = std_meas    # Standard deviation of the measurement noise

        # State Transition Matrix: how the state vector evolves from one time step to the next.
        self.A = np.array([[1, 0, dt, 0],
                           [0, 1,  0, dt],
                           [0, 0,  1, 0],
                           [0, 0,  0, 1]])

        # Control Input Matrix: how the control inputs affect the state over time.
        self.B = np.array([[0, 0, 0],
                           [0, 0.5*dt**2, 0],
                           [0, 0, 0],
                           [0, dt, 0]])

        # Control input (acceleration due to gravity)
        self.u = np.array([[0], [-9.81], [0]])
        
        # Measurement Matrix: how the state vector relates to the measurements obtained from sensors.
        self.H = np.array([[1, 0, 0, 0],
                           [0, 1, 0, 0]])
        
        # Process/State Noise Covariance Matrix
        self.Q = np.eye(4) * std_acc**2

        # Measurement Noise Covariance Matrix
        self.R = np.eye(2) * std_meas**2

        # Error Covariance Matrix
        self.P = np.eye(4)

        # State Vector
        self.x = np.zeros((4, 1))

    def predict(self):
        """
        Predicts the state and the state covariance matrix of the next time step using the process model.
        """
        # State prediction using the state transition matrix and control input
        self.x = np.dot(self.A, self.x) + np.dot(self.B, self.u)
        
        # Covariance prediction
        self.P = np.dot(np.dot(self.A, self.P), self.A.T) + self.Q

    def update(self, z):
        """
        Updates the state and the state covariance matrix using the measurement z.

        Parameters:
            z (numpy.ndarray): The measurement vector.
        """
        # Compute the Kalman gain
        S = np.dot(np.dot(self.H, self.P), self.H.T) + self.R
        K = np.dot(np.dot(self.P, self.H.T), np.linalg.inv(S))
        
        # Update the state estimate
        y = z - np.dot(self.H, self.x)
        self.x = self.x + np.dot(K, y)
        
        # Update the state covariance matrix
        I = np.eye(self.H.shape[1])
        self.P = np.dot((I - np.dot(K, self.H)) ,self.P)


