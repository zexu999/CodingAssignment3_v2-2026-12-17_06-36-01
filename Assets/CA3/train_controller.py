import json
from pathlib import Path
import time
import warnings
warnings.filterwarnings("ignore", message="Could not import matplotlib")  # cma's optional plotting
import cma
import numpy as np
import torch
from torch import nn

ROOT = Path(__file__).resolve().parent / "Data"
# UR5e: state = [q (6), qd (6)], action = joint-position targets (6).
STATE = 12
ACTION = 6
FEAT = STATE  # policy features: [q - goal (6), qd (6)]
# Per-joint gains: each UR5e joint has its own servo, so the policy learns, for every joint j,
# a position gain kp_j, a velocity gain kd_j and a bias b_j (18 numbers). They are stored as a
# full linear policy W (ACTION x FEAT, zero off the diagonals) + b for WorldModelController.
N_PARAMS = 3 * ACTION

# Must match ArmJointController (homeTargets, jointRanges, randomScale) in Unity,
# so the controller is trained on the same goal distribution it is tested on.
HOME = np.array([-1.5708, -1.5708, 1.5708, -1.5708, -1.5708, 0.0], dtype=np.float32)
JOINT_LO = np.array([-np.pi, -np.pi, -np.pi, -np.pi, -np.pi, -np.pi], dtype=np.float32)
JOINT_HI = np.array([np.pi, 0.0, np.pi, np.pi, np.pi, np.pi], dtype=np.float32)
RANDOM_SCALE = 0.35

VEL_PENALTY = 0.05
ACTION_SMOOTH_PENALTY = 0.1
ACTION_SMOOTH = 0.2
MAX_DELTA = 0.05
HOLD = 75          # ArmJointController.holdSeconds (1.5 s) / 0.02 s
HORIZON = 3 * HOLD
EPISODES = 16
CMA_ITERS = 200
CMA_SIGMA0 = 0.3
SEED = 0

# Same network as make_model() in train.py.
HIDDEN = 256


def build_dynamics():
    model = nn.Sequential(
        nn.Linear(STATE + ACTION, HIDDEN), nn.SiLU(),
        nn.Linear(HIDDEN, HIDDEN), nn.SiLU(),
        nn.Linear(HIDDEN, STATE),
    )
    path = ROOT / "dynamics.pt"
    if not path.exists():
        raise FileNotFoundError(f"Missing {path}. Run train.py first.")
    model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
    model.eval()
    return model


def load_norm():
    path = ROOT / "norm.npz"
    if not path.exists():
        raise FileNotFoundError(f"Missing {path}. Run train.py first.")
    data = np.load(path)
    return data["x_mean"], data["x_std"], data["y_mean"], data["y_std"]


def unpack(theta):
    theta = np.asarray(theta, dtype=np.float32)
    kp, kd, b = theta[:ACTION], theta[ACTION:2 * ACTION], theta[2 * ACTION:]
    w = np.zeros((ACTION, FEAT), dtype=np.float32)
    w[np.arange(ACTION), np.arange(ACTION)] = kp            # acts on q - goal
    w[np.arange(ACTION), ACTION + np.arange(ACTION)] = kd   # acts on qd
    return w, b


def policy(state, goal, w, b):
    # Linear feedback policy around the current joint angles: a = q + W [q - goal, qd] + b.
    # theta = 0 means "hold still" (a = q). CMA-ES has to discover how to move toward the goal
    # (e.g. W_pos ~ -I gives a = goal, larger gains move faster, W_vel adds damping).
    features = np.concatenate([state[..., :ACTION] - goal, state[..., ACTION:]], axis=-1)
    raw = state[..., :ACTION] + features @ w.T + b
    return np.clip(raw, JOINT_LO, JOINT_HI).astype(np.float32)


@torch.no_grad()
def step_dynamics(model, state, action, x_mean, x_std, y_mean, y_std):
    # One world-model step for a batch of states: s' = s + denorm(model(norm([s, a]))).
    x = np.concatenate([state, action], axis=-1)
    x_n = torch.as_tensor(((x - x_mean) / x_std).astype(np.float32))
    delta = model(x_n).numpy() * y_std + y_mean
    return (state + delta).astype(np.float32)


def sample_goal(rng):
    span = (JOINT_HI - JOINT_LO) * 0.5 * RANDOM_SCALE
    goal = HOME + rng.uniform(-span, span)
    return np.clip(goal, JOINT_LO, JOINT_HI).astype(np.float32)


def smooth_action(prev, raw):
    blended = (1.0 - ACTION_SMOOTH) * prev + ACTION_SMOOTH * raw
    delta = np.clip(blended - prev, -MAX_DELTA, MAX_DELTA)
    return np.clip(prev + delta, JOINT_LO, JOINT_HI).astype(np.float32)


def rollout(model, theta, x_mean, x_std, y_mean, y_std, rng):
    # EPISODES imagined episodes at once (batched through the world model), set up like the
    # Unity test: the arm starts at rest at a random goal, and a new random goal arrives every
    # HOLD steps (ArmJointController's 1.5 s hold), often while the arm is still moving.
    w, b = unpack(theta)
    start = np.stack([sample_goal(rng) for _ in range(EPISODES)])
    state = np.concatenate([start, np.zeros_like(start)], axis=-1).astype(np.float32)
    action = start.copy()
    total = np.zeros(EPISODES)
    for t in range(HORIZON):
        if t % HOLD == 0:
            goal = np.stack([sample_goal(rng) for _ in range(EPISODES)])
        new_action = smooth_action(action, policy(state, goal, w, b))
        state = step_dynamics(model, state, new_action, x_mean, x_std, y_mean, y_std)
        # Distance (not squared distance) so the last few hundredths of a radian still count.
        pos_err = np.sqrt(((state[:, :ACTION] - goal) ** 2).sum(-1))
        vel = (state[:, ACTION:] ** 2).sum(-1)
        jerk = ((new_action - action) ** 2).sum(-1)
        total -= pos_err + VEL_PENALTY * vel + ACTION_SMOOTH_PENALTY * jerk
        action = new_action
    return total / HORIZON


def fitness(theta, model, x_mean, x_std, y_mean, y_std, seed):
    # Same seed for every candidate in a generation -> same goals, fair comparison.
    rng = np.random.default_rng(seed)
    returns = rollout(model, theta, x_mean, x_std, y_mean, y_std, rng)
    return -float(np.mean(returns))


def save_controller(theta):
    w, b = unpack(theta)
    payload = {
        "feature": "q_minus_goal_and_qd",
        "policy": "a = q + W [q - goal, qd] + b",
        "state_size": STATE,
        "action_size": ACTION,
        "W": w.astype(float).reshape(-1).tolist(),
        "b": b.astype(float).tolist(),
        "joint_lo": JOINT_LO.astype(float).tolist(),
        "joint_hi": JOINT_HI.astype(float).tolist(),
        "home": HOME.astype(float).tolist(),
        "vel_penalty": VEL_PENALTY,
        "horizon": HORIZON,
    }
    path = ROOT / "controller.json"
    path.write_text(json.dumps(payload, indent=2) + "\n")
    print(f"wrote {path}")


def hold_errors(model, theta, x_mean, x_std, y_mean, y_std, seed=12345, episodes=64):
    # Imagined joint RMS error to the goal halfway through and at the end of each hold
    # (same numbers the Unity check reports), on goals not used for training.
    w, b = unpack(theta)
    rng = np.random.default_rng(seed)
    start = np.stack([sample_goal(rng) for _ in range(episodes)])
    state = np.concatenate([start, np.zeros_like(start)], axis=-1).astype(np.float32)
    action = start.copy()
    mid, end = [], []
    for t in range(HORIZON):
        if t % HOLD == 0:
            goal = np.stack([sample_goal(rng) for _ in range(episodes)])
        action = smooth_action(action, policy(state, goal, w, b))
        state = step_dynamics(model, state, action, x_mean, x_std, y_mean, y_std)
        err = float(np.sqrt(((state[:, :ACTION] - goal) ** 2).mean()))
        if t % HOLD == HOLD // 2:
            mid.append(err)
        if t % HOLD == HOLD - 1:
            end.append(err)
    return float(np.mean(mid)), float(np.mean(end))


def main():
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    model = build_dynamics()
    x_mean, x_std, y_mean, y_std = load_norm()
    print(f"policy: a = q + W[q - goal, qd] + b, per-joint gains ({N_PARAMS} parameters), "
          f"trained with CMA-ES inside the world model")
    print(f"{CMA_ITERS} generations x {EPISODES} imagined episodes x {HORIZON} steps (new goal every {HOLD} steps)")

    theta0 = np.zeros(N_PARAMS)
    base = -fitness(theta0, model, x_mean, x_std, y_mean, y_std, seed=999)
    print(f"start (theta = 0, arm holds still): imagined return {base:.4f}")

    es = cma.CMAEvolutionStrategy(theta0, CMA_SIGMA0, {"seed": SEED + 1, "verbose": -9})
    best_theta, best_f = theta0, -base
    for gen in range(1, CMA_ITERS + 1):
        candidates = es.ask()
        scores = [fitness(np.asarray(c), model, x_mean, x_std, y_mean, y_std, seed=gen)
                  for c in candidates]
        es.tell(candidates, scores)
        mean_theta = np.asarray(es.result.xfavorite)
        mean_f = fitness(mean_theta, model, x_mean, x_std, y_mean, y_std, seed=999)
        if mean_f < best_f:
            best_theta, best_f = mean_theta.copy(), mean_f
        if gen == 1 or gen % 10 == 0 or gen == CMA_ITERS:
            print(f"gen {gen:3d}  population best {-min(scores):.4f}  "
                  f"mean policy {-mean_f:.4f}  best so far {-best_f:.4f}  sigma {es.sigma:.4f}")

    print(f"\nimagined return: start {base:.4f} -> trained {-best_f:.4f}")
    before = hold_errors(model, theta0, x_mean, x_std, y_mean, y_std)
    after = hold_errors(model, best_theta, x_mean, x_std, y_mean, y_std)
    print(f"imagined joint RMS error to goal (rad), halfway / end of each {HOLD}-step hold:")
    print(f"  start (theta = 0): {before[0]:.4f} / {before[1]:.4f}")
    print(f"  trained policy:    {after[0]:.4f} / {after[1]:.4f}")
    save_controller(best_theta)


if __name__ == "__main__":
    current_time = time.time()
    main()
    end_time = time.time()
    print(f"Training time: {end_time - current_time} seconds")
