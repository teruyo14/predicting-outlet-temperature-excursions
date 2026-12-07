"""TherMoFA on a duct with one observed load, one actuator, and one outlet sensor.

Each candidate model supplies a pair of causal impulse responses, sampled every
0.2 transit times. Difference the two normalized step records to obtain impulses.
The returned controller consumes the load and outlet reading available BEFORE the
current action. The published outlet normalization is Y / 0.15. Call reset() at
the start of each episode. Training and evaluation share only the model format.
"""
import numpy as np


def forecast_row(kernels, horizon=10, reset_probability=.25, effort=.04, decay=.75):
    """Precompute one candidate model's causal sensor and control convolutions."""
    load_kernel, control_kernel = np.asarray(kernels, dtype=float)
    memory = len(load_kernel)
    if not 1 <= horizon <= memory or not 0 <= reset_probability <= 1 or effort <= 0:
        raise ValueError('Invalid horizon, reset probability, or effort penalty')

    response = np.zeros((horizon, horizon))
    for j in range(horizon):
        response[j, :j+1] = control_kernel[j::-1]
    first_move = -np.linalg.solve(response.T @ response + effort*np.eye(horizon), response.T)[0]
    past_load = np.zeros(memory)
    past_control = np.zeros(memory)
    for j, weight in enumerate(first_move):
        ages = np.arange(j+1)
        past_load[0] += weight*np.sum(load_kernel[:j+1]*(1-reset_probability)**(j-ages))
        past_load[1:memory-j] += weight*load_kernel[j+1:]
        past_control[:memory-j-1] += weight*control_kernel[j+1:]
    residual_gain = first_move @ (decay**np.arange(horizon))
    return np.r_[load_kernel, control_kernel, past_load, past_control, residual_gain]


class Controller:
    """Seven response pairs in the reported experiment; two shared, frozen gains."""
    def __init__(self, impulses, theta=(1., 1.), sensor_scale=.10, **forecast):
        rows = np.stack([forecast_row(k, **forecast) for k in impulses])
        (self.load_kernel, self.control_kernel, self.load_gain,
         self.control_gain) = np.split(rows[:, :-1], 4, axis=1)
        self.residual_gain = rows[:, -1]
        self.theta = np.asarray(theta, dtype=float).copy()
        if self.theta.shape != (2,) or sensor_scale <= 0:
            raise ValueError('Invalid policy gains or sensor scale')
        self.sensor_scale = sensor_scale
        self.reset()

    def reset(self):
        models, memory = self.load_kernel.shape
        self.load = np.zeros(memory)
        self.actions = np.zeros(memory)
        self.log_weight = np.zeros(models)
        self.first = True

    def step(self, load, outlet):
        residual = outlet - self.load_kernel @ self.load - self.control_kernel @ self.actions
        if not self.first:
            self.log_weight -= .5*(residual/self.sensor_scale)**2
        weights = np.exp(self.log_weight-self.log_weight.max())
        weights /= weights.sum()
        self.load[1:] = self.load[:-1]
        self.load[0] = load
        features = np.array([weights @ (self.load_gain @ self.load),
                             weights @ (self.control_gain @ self.actions + self.residual_gain*residual)])
        action = float(np.clip(self.theta @ features, -1, 1))
        self.actions[1:] = self.actions[:-1]
        self.actions[0] = action
        self.first = False
        return action


def eight_trials(theta, radius, evaluate):
    """One update. Both evaluate(points) calls reuse the SAME training contexts.

    Each entry returned by evaluate is the true mean episodic cost for that point.
    The eighth trial measures the proposed move on the simulator. Return the new
    gains, the initial seven costs and the eighth cost.
    """
    if not 0 < radius <= .45:
        raise ValueError('Radius outside the gain box')
    center = np.clip(np.asarray(theta, dtype=float), .55+radius, 1.45-radius)
    directions = np.array([[1., 0.], [0., 1.], [2**-.5, 2**-.5]])
    probes = np.vstack([center, center+radius*directions, center-radius*directions])
    costs = np.asarray(evaluate(probes))
    if costs.shape != (7,):
        raise ValueError('Expected one common-context mean cost per probe')
    slope = (costs[1:4]-costs[4:7])/2
    curvature = costs[1:4]+costs[4:7]-2*costs[0]
    mixed = curvature[2]-.5*(curvature[0]+curvature[1])
    axis = np.linspace(-1, 1, 17)
    unit = np.array([(a, b) for a in axis for b in axis if a*a+b*b <= 1])
    quadratic = unit @ slope[:2] + .5*(unit**2) @ curvature[:2] + mixed*unit[:, 0]*unit[:, 1]
    candidate = center + radius*unit[np.argmin(quadratic)]
    eighth = float(np.asarray(evaluate(candidate[None]))[0])
    chosen = candidate if eighth < costs[0] else center
    return chosen, costs, eighth


def fit_radius(batches, radius, evaluate, validate):
    """Fit one seed and radius. Each batch contains 16 training contexts.

    evaluate(batch, points) returns the mean cost of each point on those contexts.
    validate(theta) uses a separate, fixed validation set. The reported run uses
    48 batches, validates every eight updates, and averages up to 24 iterates.
    """
    theta = np.ones(2)
    history = [(0, float(validate(theta)), theta.copy())]
    iterates = []
    decisions = []
    for k, batch in enumerate(batches, 1):
        theta, first_seven, eighth = eight_trials(theta, radius, lambda points: evaluate(batch, points))
        decisions.append(bool(eighth < first_seven[0]))
        iterates.append(theta.copy())
        if k % 8 == 0:
            average = np.mean(iterates[-24:], axis=0)
            history.append((k, float(validate(average)), average))
    selected = min(history, key=lambda entry: entry[1])[2]
    return selected, history, decisions
