import numpy as np


class DualAveraging:
    def __init__(self, step_size, target):
        self.target = target
        self.restart(step_size)

    def restart(self, step_size):
        self.mu = np.log(10 * step_size)
        self.log_step = np.log(step_size)
        self.log_step_average = 0.0
        self.error = 0.0
        self.count = 0

    def update(self, accept_statistic):
        self.count += 1
        weight = 1 / (self.count + 10)
        self.error = (1 - weight) * self.error + weight * (self.target - accept_statistic)
        self.log_step = self.mu - np.sqrt(self.count) / 0.05 * self.error
        decay = self.count ** -0.75
        self.log_step_average = decay * self.log_step + (1 - decay) * self.log_step_average

    @property
    def step_size(self):
        return float(np.exp(self.log_step))

    @property
    def averaged_step_size(self):
        return float(np.exp(self.log_step_average))


def leapfrog(target, position, momentum, gradient, step, inverse_mass):
    momentum = momentum + 0.5 * step * gradient
    position = position + step * inverse_mass * momentum
    log_density, gradient = target(position)
    momentum = momentum + 0.5 * step * gradient
    return position, momentum, log_density, gradient


def initial_step_size(target, position, log_density, gradient, inverse_mass, rng):
    step = 0.5
    momentum = rng.normal(size=position.size) / np.sqrt(inverse_mass)
    energy = log_density - 0.5 * np.sum(inverse_mass * momentum**2)
    _, new_momentum, new_density, _ = leapfrog(
        target, position, momentum, gradient, step, inverse_mass
    )
    change = new_density - 0.5 * np.sum(inverse_mass * new_momentum**2) - energy
    direction = 1 if np.isfinite(change) and change > np.log(0.8) else -1
    for _ in range(40):
        step *= 2.0**direction
        _, new_momentum, new_density, _ = leapfrog(
            target, position, momentum, gradient, step, inverse_mass
        )
        change = new_density - 0.5 * np.sum(inverse_mass * new_momentum**2) - energy
        if not np.isfinite(change):
            change = -np.inf
        if (direction == 1 and change < np.log(0.8)) or (direction == -1 and change > np.log(0.8)):
            break
    return step


class TrajectoryNode:
    __slots__ = (
        "left",
        "right",
        "proposal",
        "log_weight",
        "momentum_sum",
        "accept_sum",
        "steps",
        "divergent",
        "turning",
    )

    def __init__(self, state, log_weight, accept, divergent):
        self.left = state
        self.right = state
        self.proposal = state
        self.log_weight = log_weight
        self.momentum_sum = state[1].copy()
        self.accept_sum = accept
        self.steps = 1
        self.divergent = divergent
        self.turning = False


def has_turned(momentum_sum, left_momentum, right_momentum, inverse_mass):
    scaled = inverse_mass * momentum_sum
    return np.dot(scaled, left_momentum) <= 0 or np.dot(scaled, right_momentum) <= 0


def build_subtree(target, state, depth, direction, step, inverse_mass, initial_energy, rng):
    if depth == 0:
        position, momentum, log_density, gradient = leapfrog(
            target, state[0], state[1], state[3], direction * step, inverse_mass
        )
        log_weight = log_density - 0.5 * np.sum(inverse_mass * momentum**2) - initial_energy
        if not np.isfinite(log_weight):
            log_weight = -np.inf
        return TrajectoryNode(
            (position, momentum, log_density, gradient),
            log_weight,
            min(1.0, np.exp(min(log_weight, 0.0))),
            log_weight < -1000,
        )
    first = build_subtree(
        target, state, depth - 1, direction, step, inverse_mass, initial_energy, rng
    )
    if first.divergent or first.turning:
        return first
    edge = first.right if direction == 1 else first.left
    second = build_subtree(
        target, edge, depth - 1, direction, step, inverse_mass, initial_energy, rng
    )
    first.accept_sum += second.accept_sum
    first.steps += second.steps
    if second.divergent or second.turning:
        first.divergent = second.divergent
        first.turning = True
        return first
    combined = np.logaddexp(first.log_weight, second.log_weight)
    if np.log(rng.random()) < second.log_weight - combined:
        first.proposal = second.proposal
    first.log_weight = combined
    first.momentum_sum = first.momentum_sum + second.momentum_sum
    if direction == 1:
        first.right = second.right
    else:
        first.left = second.left
    first.turning = has_turned(
        first.momentum_sum, first.left[1], first.right[1], inverse_mass
    )
    return first


def transition(target, position, log_density, gradient, step, inverse_mass, max_depth, rng):
    momentum = rng.normal(size=position.size) / np.sqrt(inverse_mass)
    initial_energy = log_density - 0.5 * np.sum(inverse_mass * momentum**2)
    state = (position, momentum, log_density, gradient)
    left, right, proposal = state, state, state
    log_weight, momentum_sum = 0.0, momentum.copy()
    accept_sum, steps, divergent, depth = 0.0, 0, False, 0
    while depth < max_depth:
        direction = 1 if rng.random() < 0.5 else -1
        edge = right if direction == 1 else left
        subtree = build_subtree(
            target, edge, depth, direction, step, inverse_mass, initial_energy, rng
        )
        accept_sum += subtree.accept_sum
        steps += subtree.steps
        depth += 1
        if subtree.divergent:
            divergent = True
            break
        if subtree.turning:
            break
        if np.log(rng.random()) < subtree.log_weight - log_weight:
            proposal = subtree.proposal
        log_weight = np.logaddexp(log_weight, subtree.log_weight)
        momentum_sum = momentum_sum + subtree.momentum_sum
        if direction == 1:
            right = subtree.right
        else:
            left = subtree.left
        if has_turned(momentum_sum, left[1], right[1], inverse_mass):
            break
    return proposal[0], proposal[2], proposal[3], accept_sum / max(steps, 1), divergent, depth


def adaptation_schedule(warmup):
    start = max(int(0.15 * warmup), 10)
    end = warmup - max(int(0.1 * warmup), 10)
    boundaries, width, position = [], 25, start
    while position + width <= end:
        following = position + width
        if following + 2 * width > end:
            following = end
        boundaries.append(following)
        position = following
        width *= 2
    return start, end, set(boundaries)


def sample_chain(target, start, warmup, draws, rng, target_accept=0.9, max_depth=8):
    position = np.array(start, float)
    log_density, gradient = target(position)
    inverse_mass = np.ones(position.size)
    step = initial_step_size(target, position, log_density, gradient, inverse_mass, rng)
    adaptation = DualAveraging(step, target_accept)
    window_start, window_end, boundaries = adaptation_schedule(warmup)
    window, kept = [], np.empty((draws, position.size))
    densities, divergences, depths = np.empty(draws), 0, np.empty(draws)
    for iteration in range(warmup + draws):
        warming = iteration < warmup
        current_step = adaptation.step_size if warming else adaptation.averaged_step_size
        position, log_density, gradient, accept, divergent, depth = transition(
            target, position, log_density, gradient, current_step, inverse_mass, max_depth, rng
        )
        if warming:
            adaptation.update(accept)
            if window_start <= iteration < window_end:
                window.append(position.copy())
            if iteration + 1 in boundaries and len(window) > 5:
                block = np.array(window)
                count = len(block)
                variance = block.var(axis=0, ddof=1)
                inverse_mass = count / (count + 5) * variance + 1e-3 * 5 / (count + 5)
                window = []
                step = initial_step_size(
                    target, position, log_density, gradient, inverse_mass, rng
                )
                adaptation.restart(step)
        else:
            index = iteration - warmup
            kept[index] = position
            densities[index] = log_density
            depths[index] = depth
            divergences += int(divergent)
    return kept, {
        "divergences": divergences,
        "step_size": adaptation.averaged_step_size,
        "mean_depth": float(depths.mean()),
        "max_depth_hits": int(np.sum(depths >= max_depth)),
        "log_density": densities,
    }


def sample(target, dimension, chains=4, warmup=1000, draws=1500, seed=0, target_accept=0.9,
           max_depth=8, start_scale=0.5):
    sequence = np.random.SeedSequence(seed)
    kept, statistics = [], []
    for child in sequence.spawn(chains):
        rng = np.random.default_rng(child)
        start = rng.normal(scale=start_scale, size=dimension)
        chain, information = sample_chain(
            target, start, warmup, draws, rng, target_accept, max_depth
        )
        kept.append(chain)
        statistics.append(information)
    return np.array(kept), statistics
