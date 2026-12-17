import numpy as np
import torch
import time
import warnings
from pathlib import Path
from torch import nn

ROOT = Path(__file__).resolve().parent / "Data"
# UR5e: state = [q (6), qd (6)], action = joint-position targets q* (6).
STATE = 12
ACTION = 6

HIDDEN = 256
EPOCHS = 40
BATCH = 512
LR = 1e-3
VAL_FRACTION = 0.1
MULTI_STEP_HORIZON = 20
MULTI_STEP_BATCH = 256
MULTI_STEP_WEIGHT = 1.0
SEED = 0


def make_model():
    # Input: normalized [s, a] (18). Output: normalized delta s' - s (12).
    return nn.Sequential(
        nn.Linear(STATE + ACTION, HIDDEN), nn.SiLU(),
        nn.Linear(HIDDEN, HIDDEN), nn.SiLU(),
        nn.Linear(HIDDEN, STATE),
    )


def mean_std(z):
    return z.mean(0), z.std(0) + 1e-6


def norm(z, mean, std):
    return (z - mean) / std


def save_norm_json(x_mean, x_std, y_mean, y_std):
    arrays = {"x_mean": x_mean, "x_std": x_std, "y_mean": y_mean, "y_std": y_std}
    lines = ["{"]
    keys = list(arrays)
    for index, key in enumerate(keys):
        values = ", ".join(f"{float(value):.8f}" for value in arrays[key])
        comma = "," if index < len(keys) - 1 else ""
        lines.append(f'  "{key}": [{values}]{comma}')
    lines.append("}")
    (ROOT / "norm.json").write_text("\n".join(lines) + "\n")


def load_rollout():
    path = ROOT / "rollout.csv"
    if not path.exists() or path.stat().st_size == 0:
        raise FileNotFoundError(f"No rollout at {path}. Enable RolloutRecorder and Play.")
    data = np.loadtxt(path, delimiter=",", dtype=np.float32)
    if data.ndim == 1:
        data = data.reshape(1, -1)
    if data.shape[1] != STATE + ACTION + STATE:
        raise ValueError(f"Expected {STATE + ACTION + STATE} columns, found {data.shape[1]}.")
    return data


def predict_delta(model, state, action, x_mean, x_std, y_mean, y_std):
    x = np.concatenate([state, action], axis=-1)
    x_n = (x - x_mean) / x_std
    with torch.no_grad():
        delta_n = model(torch.as_tensor(x_n)).numpy()
    return delta_n * y_std + y_mean


def joint_rmse(pred, true):
    err = pred[..., 0:ACTION] - true[..., 0:ACTION]
    return float(np.sqrt((err ** 2).sum(axis=-1).mean()))


def open_loop_rmse(model, data, start, x_mean, x_std, y_mean, y_std, horizon):
    end = len(data) - horizon
    if end <= start:
        return float("nan")
    idx = np.arange(start, end)
    if len(idx) > 2000:
        idx = idx[:: max(1, len(idx) // 2000)]
    state = data[idx, 0:STATE].copy()
    for t in range(horizon):
        action = data[idx + t, STATE:STATE + ACTION]
        state = state + predict_delta(model, state, action, x_mean, x_std, y_mean, y_std)
    return joint_rmse(state, data[idx + horizon, 0:STATE])


def multi_step_loss(model, data, split, x_mean, x_std, y_mean, y_std, horizon, batch, loss_fn):
    # Roll the model forward on its own predictions for `horizon` steps from random
    # start rows in the training part, feeding the recorded actions, and compare the
    # imagined states with the recorded ones (in units of each state's std).
    # This teaches the model to stay accurate when its own errors are fed back in,
    # which is exactly how WorldModelDriver and the controller use it.
    starts = np.random.randint(0, split - horizon, size=batch)
    x_mean_t, x_std_t = torch.as_tensor(x_mean), torch.as_tensor(x_std)
    y_mean_t, y_std_t = torch.as_tensor(y_mean), torch.as_tensor(y_std)
    s_std = x_std_t[:STATE]
    state = torch.as_tensor(data[starts, 0:STATE])
    loss = 0.0
    for t in range(horizon):
        action = torch.as_tensor(data[starts + t, STATE:STATE + ACTION])
        x_n = (torch.cat([state, action], dim=-1) - x_mean_t) / x_std_t
        state = state + model(x_n) * y_std_t + y_mean_t
        target = torch.as_tensor(data[starts + t, STATE + ACTION:])
        loss = loss + loss_fn(state / s_std, target / s_std)
    return loss / horizon


def export_onnx(model):
    # The ONNX graph takes the normalized (1, 18) input and returns the normalized (1, 12) delta;
    # WorldModelDriver applies norm.json on both sides, same as predict_delta above.
    warnings.filterwarnings("ignore", category=DeprecationWarning)
    torch.onnx.export(
        model, torch.zeros(1, STATE + ACTION), str(ROOT / "dynamics.onnx"),
        dynamo=False, input_names=["input"], output_names=["delta"], opset_version=15)


def train_world_model(data):
    torch.manual_seed(SEED)
    np.random.seed(SEED)

    s, a, s2 = data[:, 0:STATE], data[:, STATE:STATE + ACTION], data[:, STATE + ACTION:]
    x = np.concatenate([s, a], axis=1)
    y = s2 - s

    # Chronological split: the last VAL_FRACTION of the run is never trained on.
    split = int(len(data) * (1.0 - VAL_FRACTION))
    x_mean, x_std = mean_std(x[:split])
    y_mean, y_std = mean_std(y[:split])

    x_train = torch.as_tensor(norm(x[:split], x_mean, x_std))
    y_train = torch.as_tensor(norm(y[:split], y_mean, y_std))
    print(f"rollout: {len(data)} transitions, train {split}, validation {len(data) - split}")
    print(f"model: MLP {STATE + ACTION} -> {HIDDEN} -> {HIDDEN} -> {STATE} (predicts s' - s), "
          f"multi-step horizon {MULTI_STEP_HORIZON}")

    model = make_model()
    opt = torch.optim.Adam(model.parameters(), lr=LR)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=EPOCHS)
    loss_fn = nn.MSELoss()
    steps_per_epoch = split // BATCH

    for epoch in range(1, EPOCHS + 1):
        model.train()
        perm = torch.randperm(split)
        total_one, total_multi = 0.0, 0.0
        for i in range(steps_per_epoch):
            idx = perm[i * BATCH:(i + 1) * BATCH]
            one = loss_fn(model(x_train[idx]), y_train[idx])
            multi = multi_step_loss(model, data, split, x_mean, x_std, y_mean, y_std,
                                    MULTI_STEP_HORIZON, MULTI_STEP_BATCH, loss_fn)
            loss = one + MULTI_STEP_WEIGHT * multi
            opt.zero_grad()
            loss.backward()
            opt.step()
            total_one += one.item()
            total_multi += multi.item()
        sched.step()

        if epoch == 1 or epoch % 5 == 0 or epoch == EPOCHS:
            model.eval()
            pred = s[split:] + predict_delta(model, s[split:], a[split:], x_mean, x_std, y_mean, y_std)
            print(f"epoch {epoch:3d}  one-step loss {total_one / steps_per_epoch:.5f}  "
                  f"multi-step loss {total_multi / steps_per_epoch:.5f}  "
                  f"val one-step joint RMSE {joint_rmse(pred, s2[split:]):.5f} rad")

    model.eval()
    pred = s[split:] + predict_delta(model, s[split:], a[split:], x_mean, x_std, y_mean, y_std)
    print("\nvalidation results (joint angles, rad):")
    print(f"  one-step RMSE          {joint_rmse(pred, s2[split:]):.5f}")
    for horizon in (10, 50, 100):
        rmse = open_loop_rmse(model, data, split, x_mean, x_std, y_mean, y_std, horizon)
        print(f"  open-loop {horizon:3d}-step RMSE {rmse:.5f}")

    torch.save(model.state_dict(), ROOT / "dynamics.pt")
    np.savez(ROOT / "norm.npz", x_mean=x_mean, x_std=x_std, y_mean=y_mean, y_std=y_std)
    save_norm_json(x_mean, x_std, y_mean, y_std)
    export_onnx(model)
    print(f"\nwrote {ROOT / 'dynamics.pt'}, dynamics.onnx, norm.json, norm.npz")


if __name__ == "__main__":
    current_time = time.time()
    train_world_model(load_rollout())
    end_time = time.time()
    print(f"Training time: {end_time - current_time} seconds")
