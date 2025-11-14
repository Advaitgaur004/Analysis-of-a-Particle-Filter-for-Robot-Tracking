import numpy as np
import matplotlib.pyplot as plt


N_PARTICLES = 100
FILTER_PROCESS_DIST_SIGMA = 0.1
FILTER_PROCESS_TURN_SIGMA = 0.05  
FILTER_MEASUREMENT_SIGMA = 1.0 
TRUE_PROCESS_DIST_SIGMA = 0.1
TRUE_PROCESS_TURN_SIGMA = 0.05
TRUE_MEASUREMENT_SIGMA = 0.1
LANDMARKS = np.array([[5, 5],
                    [10, 2],
                    [2, 12]])

SIM_STEPS = 50

def gaussian_pdf(x, mu, sigma):
    """
    Calculates the probability density of a Gaussian distribution.
    
    Args:
        x: The value to evaluate.
        mu: The mean of the distribution.
        sigma: The standard deviation of the distribution.
        
    Returns:
        The probability density at x.
    """
    return (1.0 / (np.sqrt(2 * np.pi) * sigma)) * \
           np.exp(- (x - mu)**2 / (2 * sigma**2))

def move_robot(state, dist, turn_angle, dist_noise, turn_noise):
    """
    Simulates the movement of a single robot (true state) with noise.
    
    Args:
        state: [x, y, theta] array for the robot.
        dist: The command distance to move.
        turn_angle: The command angle to turn.
        dist_noise: The amount of noise to add to the distance.
        turn_noise: The amount of noise to add to the turn.
        
    Returns:
        The new [x, y, theta] state.
    """
    noisy_dist = dist + np.random.randn() * dist_noise
    noisy_turn = turn_angle + np.random.randn() * turn_noise
    new_theta = state[2] + noisy_turn
    new_x = state[0] + noisy_dist * np.cos(new_theta)
    new_y = state[1] + noisy_dist * np.sin(new_theta)
    new_theta = (new_theta + np.pi) % (2 * np.pi) - np.pi
    
    return np.array([new_x, new_y, new_theta])

def get_true_measurements(true_state, landmarks, noise_sigma):
    """
    Simulates the robot's sensors measuring distances to landmarks.
    
    Args:
        true_state: [x, y, theta] of the true robot.
        landmarks: (K, 2) array of K landmark positions.
        noise_sigma: The standard deviation of the sensor noise.
        
    Returns:
        An array of K noisy distance measurements.
    """
    robot_pos = true_state[:2]
    true_dists = np.linalg.norm(robot_pos - landmarks, axis=1)
    noisy_dists = true_dists + (np.random.randn(len(landmarks)) * noise_sigma)
    return noisy_dists

def propagate_particles(particles, dist, turn_angle, dist_noise_sigma, turn_noise_sigma):
    """
    Implements the 'propagate' (or 'predict') step.
    Moves each particle according to the motion model with its *own* noise.
    
    Args:
        particles: (N, 3) array of [x, y, theta] particle states.
        dist: The command distance.
        turn_angle: The command turn angle.
        dist_noise_sigma: Std deviation for distance noise.
        turn_noise_sigma: Std deviation for turn noise.
        
    Returns:
        The new (N, 3) array of propagated particles.
    """
    N = len(particles)
    d_noise = np.random.randn(N) * dist_noise_sigma
    t_noise = np.random.randn(N) * turn_noise_sigma
    particles[:, 2] += turn_angle + t_noise
    particles[:, 0] += (dist + d_noise) * np.cos(particles[:, 2])
    particles[:, 1] += (dist + d_noise) * np.sin(particles[:, 2])
    particles[:, 2] = (particles[:, 2] + np.pi) % (2 * np.pi) - np.pi
    
    return particles

def update_weights(particles, weights, measurements, landmarks, measurement_sigma):
    """
    Implements the 'update' step.
    Calculates the importance weight for each particle based on
    how well its state explains the sensor measurements.
    
    Args:
        particles: (N, 3) array of particle states.
        weights: (N,) array of current particle weights.
        measurements: (K,) array of noisy sensor readings from the true robot.
        landmarks: (K, 2) array of landmark positions.
        measurement_sigma: Std deviation for measurement noise.
        
    Returns:
        The new (N,) array of updated, normalized weights.
    """
    for i in range(len(particles)):
        particle_pos = particles[i, :2]
        hypothetical_dists = np.linalg.norm(particle_pos - landmarks, axis=1)
        prob = 1.0
        for m_true, m_hypo in zip(measurements, hypothetical_dists):
            prob *= gaussian_pdf(m_true, m_hypo, measurement_sigma)
            
        weights[i] = prob
        
    weights += 1e-300
    weights /= np.sum(weights)
    return weights

def resample(particles, weights):
    """
    Implements the 'resampling' step.
    Kills particles with low weights and duplicates particles with high weights.
    Uses "Systematic Resampling" for efficiency.
    
    Args:
        particles: (N, 3) array of particle states.
        weights: (N,) array of particle weights.
        
    Returns:
        A new (N, 3) particle array and a new (N,) uniform weights array.
    """
    N = len(particles)
    new_particles = np.zeros_like(particles)
    cum_sum = np.cumsum(weights)
    step = 1.0 / N
    start = (np.random.rand() * step)
    pointers = start + np.arange(N) * step
    i, j = 0, 0
    while i < N:
        if pointers[i] < cum_sum[j]:
            new_particles[i] = particles[j]
            i += 1
        else:
            j += 1
    new_weights = np.ones(N) / N
    return new_particles, new_weights

if __name__ == "__main__":
    
    true_state = np.array([2.0, 2.0, np.pi / 4]) 
    particles = np.random.rand(N_PARTICLES, 3)
    particles[:, 0] *= 15.0  # x-range
    particles[:, 1] *= 15.0  # y-range
    particles[:, 2] = (particles[:, 2] * 2 * np.pi) - np.pi
    weights = np.ones(N_PARTICLES) / N_PARTICLES
    move_dist = 1.0
    move_turn = np.deg2rad(10)
    plt.ion()
    fig, ax = plt.subplots(figsize=(10, 8))
    
    for t in range(SIM_STEPS):
        print(f"--- Step {t+1} / {SIM_STEPS} ---")
        true_state = move_robot(
            true_state, move_dist, move_turn,
            TRUE_PROCESS_DIST_SIGMA, TRUE_PROCESS_TURN_SIGMA
        )
        measurements = get_true_measurements(
            true_state, LANDMARKS, TRUE_MEASUREMENT_SIGMA
        )
        particles = propagate_particles(
            particles, move_dist, move_turn,
            FILTER_PROCESS_DIST_SIGMA, FILTER_PROCESS_TURN_SIGMA
        )
        weights = update_weights(
            particles, weights, measurements, LANDMARKS, FILTER_MEASUREMENT_SIGMA
        )
        particles, weights = resample(particles, weights)
        pos_variance = np.var(particles[:, :2], axis=0)
        print(f"Position Variance (x, y): {pos_variance}")
        ax.clear()
        ax.plot(LANDMARKS[:, 0], LANDMARKS[:, 1], 'ko', markersize=10, label='Landmarks')
        ax.plot(true_state[0], true_state[1], 'rs', markersize=12, label='True Robot')
        
        '''
        Plot Particles with size proportional to weight
        (Weights are uniform after resampling, so this shows the
        previous step's weights if plotted before resampling.
        Plotting after shows the new cloud.)
        
        To meet the assignment req, let's plot based on previous weight
        (Let's modify the loop slightly for this)
       
        Re-ordering for better visualization
        
        Re-running with better plotting order
        We need weights before resampling to show size.
        
        1. Simulate True Robot (as before)
        2. Simulate Measurements (as before)
        3. Propagate Particles (as before)
        4. Update Weights (as before)
        '''
        
        ax.clear()
        ax.plot(LANDMARKS[:, 0], LANDMARKS[:, 1], 'ko', markersize=10, label='Landmarks')
        ax.plot(true_state[0], true_state[1], 'rs', markersize=12, label='True Robot')
        plot_sizes = weights * N_PARTICLES * 50
        
        ax.scatter(particles[:, 0], particles[:, 1], s=plot_sizes,
                   c='blue', alpha=0.3, label='Particles')
        
        best_particle = particles[np.argmax(weights)]
        ax.plot(best_particle[0], best_particle[1], 'g*',
                markersize=15, label='Highest Weight Particle')
        pos_variance = np.var(particles[:, :2], axis=0)
        
        ax.set_title(f"Particle Filter - Step {t+1}\n"
                     f"Variance: x={pos_variance[0]:.3f}, y={pos_variance[1]:.3f}")
        ax.legend()
        ax.set_xlim(0, 15)
        ax.set_ylim(0, 15)   
        plt.pause(0.1)
        particles, weights = resample(particles, weights)
    

    print("Simulation finished.")
    plt.ioff()
    plt.show()