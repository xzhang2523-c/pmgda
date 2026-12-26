"""One independent PPO policy per (task, ray, seed) on the endpoint-derived grid."""

import argparse
import copy
import json
import math
import time
from contextlib import ExitStack
from pathlib import Path

import numpy as np
import torch
from torch import nn

from .direction import actor_advantage
from .environment import environment_contract, make_pgmorl
from .ppo import PGMorlActorCritic, clipped_policy_loss, log_density, vector_gae
from .rays import (
    BATCH,
    COUNT,
    ENVS,
    EVALUATIONS,
    RAYS,
    SIGMA,
    STEP_SIZE,
    STEPS,
    TASKS,
    UPDATES,
)

GAMMA = 0.99
EPOCHS = 8
MINIBATCH = 256


class Moments:
    """Parallel update of population mean and variance across rollout batches."""

    def __init__(self, width):
        self.count = 0
        self.mean = np.zeros(width)
        self.var = np.ones(width)

    def update(self, data):
        data = np.asarray(data, dtype=np.float64).reshape(-1, self.mean.size)
        self.count += len(data)
        p = len(data) / self.count
        delta = data.mean(axis=0) - self.mean
        self.var = (1 - p) * (self.var + p * delta**2) + p * data.var(axis=0)
        self.mean += p * delta

    def transform(self, x):
        z = (x - self.mean) / np.sqrt(self.var + 1e-8)
        return torch.from_numpy(np.clip(z, -10, 10).astype(np.float32))


def active_objective(returns, weights):
    """Maximize min_i J_i / w_i on the support of w (origin reference)."""
    support = np.flatnonzero(weights > 0)
    if not len(support):
        raise ValueError("An active objective requires a positive ray component")
    return int(support[np.argmin(returns[support] / weights[support])])


def make_model(env, outputs=1):
    space = env.action_space
    model = PGMorlActorCritic(
        env.observation_space.shape[0],
        space.low.tolist(),
        space.high.tolist(),
        objective_dimension=outputs,
    )
    for net, gain in ((model.actor, 0.01), (model.critic, 1.0)):
        for layer in net:
            if isinstance(layer, nn.Linear):
                nn.init.orthogonal_(layer.weight, gain if layer is net[-1] else math.sqrt(2))
                nn.init.zeros_(layer.bias)
    return model


@torch.no_grad()
def evaluate(env, model, stats, seed):
    """One deterministic rollout. Sum both raw reward coordinates until done."""
    obs, _ = env.reset(seed=seed)
    total = np.zeros(2, dtype=np.float64)
    length = 0
    while True:
        action = model.action(model.actor(stats.transform(obs)))
        obs, reward, terminated, truncated, _ = env.step(action.numpy())
        total += reward
        length += 1
        if terminated or truncated:
            return {"returns": total.tolist(), "length": length}


def optimize(model, optimizer, x, latent, advantage, target):
    x = x.flatten(0, 1)
    latent = latent.flatten(0, 1)
    advantage = advantage.reshape(-1, 1)
    advantage = (advantage - advantage.mean()) / (advantage.std() + 1e-8)
    target = target.flatten(0, 1)
    if target.shape != (len(x), model.critic[-1].out_features):
        raise ValueError("Expected one value target per transition and objective")
    with torch.no_grad():
        old = log_density(model, x, latent)
    for _ in range(EPOCHS):
        for ids in torch.randperm(BATCH).split(MINIBATCH):
            ratio_log = log_density(model, x[ids], latent[ids]) - old[ids]
            policy = clipped_policy_loss(ratio_log, advantage[ids], x.new_ones(1), 0.2)
            loss = policy + 0.5 * (model.critic(x[ids]) - target[ids]).square().mean()
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 0.5, error_if_nonfinite=True)
            optimizer.step()


def load_policy(path, model, stats):
    with np.load(path, allow_pickle=False) as data:
        stats.mean, stats.var = data["mean"], data["var"]
        model.load_state_dict({k: torch.from_numpy(data[k]) for k in model.state_dict()})


def train(
    task,
    ray,
    seed,
    output,
    *,
    updates=UPDATES,
    step_size=STEP_SIZE,
    device="cpu",
    method="pmgda",
    sigma=SIGMA,
):
    """Train one fresh policy. Use a distinct output directory per method."""
    import gymnasium
    import mujoco

    if task not in TASKS or method not in ("ls", "mtche", "pmgda"):
        raise ValueError("Unknown task or method")
    if ray not in range(COUNT) or updates < 1 or seed < 0 or not 0 < step_size < 1:
        raise ValueError("Expected ray 0..5, positive updates and step size, and nonnegative seed")
    if method == "pmgda" and not 0 < sigma <= 1:
        raise ValueError("PMGDA needs sigma in (0,1]")
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    name = f"MO-{task}-v2"
    tag = f"{task}-{ray}-{seed}"
    if any((output / f"{tag}.{suffix}").exists() for suffix in ("json", "npz")):
        raise FileExistsError(f"Output already exists for {tag} in {output}")
    weights = np.asarray(RAYS[task][ray])
    mtche = method == "mtche"
    pmgda = method == "pmgda"
    outputs = 2 if mtche or pmgda else 1
    torch.manual_seed(seed)
    start = time.monotonic()
    with ExitStack() as stack:

        def make():
            env = make_pgmorl(name)
            stack.callback(env.close)
            return env

        envs = [make() for _ in range(ENVS)]
        test = make()
        model = make_model(test, outputs)
        obs = np.stack([e.reset(seed=seed * ENVS + i)[0] for i, e in enumerate(envs)])
        stats, scale = Moments(obs.shape[1]), Moments(outputs)
        # Simulation and evaluation stay on CPU. Only the batched optimizer needs CUDA.
        learner = model if device == "cpu" else copy.deepcopy(model).to(device)
        lr = step_size
        optimizer = torch.optim.Adam(learner.parameters(), lr=lr, eps=1e-5)
        raw = np.empty((STEPS, *obs.shape))
        final = np.empty_like(raw)
        vectors = np.empty((STEPS, ENVS, 2))
        trace = np.zeros((ENVS, outputs))
        discounted = np.empty((STEPS, ENVS, outputs))
        term = np.empty((STEPS, ENVS), dtype=bool)
        selection = []
        active_history = []
        corrections = []
        done = np.empty_like(term)
        latent = torch.empty(STEPS, ENVS, model.log_std.numel())
        x = torch.empty(raw.shape)
        evaluations = []
        for update in range(1, updates + 1):
            optimizer.param_groups[0]["lr"] = lr
            with torch.no_grad():
                if mtche or pmgda:
                    # A separate deterministic, complete trajectory under this exact policy.
                    # Only its return determines which PPO advantage to optimize.
                    probe = evaluate(test, model, stats, seed)
                    estimate = np.asarray(probe["returns"])
                    if mtche:
                        active = active_objective(estimate, weights)
                        active_history.append(active)
                    selection.append([*probe["returns"], probe["length"]])
                noise = torch.randn_like(latent) * model.log_std.exp()
                for t in range(STEPS):
                    raw[t] = obs
                    x[t] = stats.transform(obs)
                    latent[t] = model.actor(x[t]) + noise[t]
                    actions = model.action(latent[t]).numpy()
                    for i, env in enumerate(envs):
                        nxt, reward, stop, limit, _ = env.step(actions[i])
                        final[t, i] = nxt
                        vectors[t, i] = reward
                        term[t, i], done[t, i] = stop, stop or limit
                        obs[i] = env.reset()[0] if done[t, i] else nxt
                if mtche or pmgda:
                    signal = vectors
                else:
                    signal = (vectors @ weights)[..., None]
                for t in range(STEPS):
                    trace = GAMMA * trace + signal[t]
                    discounted[t] = trace
                    trace[done[t]] = 0
                scale.update(discounted)
                rewards = torch.as_tensor(signal / np.sqrt(scale.var + 1e-8), dtype=torch.float32)
                advantage, target = vector_gae(
                    rewards,
                    model.critic(x),
                    model.critic(stats.transform(final)),
                    torch.from_numpy(term),
                    torch.from_numpy(done),
                    GAMMA,
                    0.95,
                )
                if mtche:
                    # Positive reciprocal factor cancels during advantage standardization.
                    advantage = advantage[..., active : active + 1]
            if pmgda:
                advantage, decrease = actor_advantage(
                    model, x, latent, advantage, np.sqrt(scale.var + 1e-8), estimate, weights, sigma
                )
                corrections.append(decrease)
            optimize(
                learner,
                optimizer,
                x.to(device),
                latent.to(device),
                advantage.to(device),
                target.to(device),
            )
            if learner is not model:
                model.load_state_dict(learner.state_dict())
            stats.update(raw)
            if update > updates - EVALUATIONS:
                evaluations.append(dict(update=update, **evaluate(test, model, stats, seed)))
            if update == 1 or update % 32 == 0 or update == updates:
                fps = update * BATCH / (time.monotonic() - start)
                print(tag, update, round(fps), round(float(signal.mean()), 4), flush=True)
        record = {
            "step_size": lr,
            "device": device,
            "schedule": "constant",
            "environment": name,
            "method": method,
            "xml_sha256": environment_contract(name)["xml_sha256"],
            "versions": {
                "torch": str(torch.__version__),
                "numpy": np.__version__,
                "mujoco": mujoco.__version__,
                "gymnasium": gymnasium.__version__,
            },
            "ray": ray,
            "weights": weights.tolist(),
            "seed": seed,
            "steps": updates * BATCH,
            "evaluations": evaluations,
        }
        if mtche:
            record.update(active=active_history, selection=selection)
        if pmgda:
            record.update(sigma=sigma, selection=selection, decrease=corrections)
        np.savez_compressed(
            output / f"{tag}.npz",
            mean=stats.mean,
            var=stats.var,
            **{k: v.detach().numpy() for k, v in model.state_dict().items()},
        )
        (output / f"{tag}.json").write_text(
            json.dumps(record, allow_nan=False) + "\n", encoding="utf-8"
        )

    return output / f"{tag}.json"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", choices=TASKS, default="Ant")
    parser.add_argument("--method", choices=("ls", "mtche", "pmgda"), default="pmgda")
    parser.add_argument("--ray", type=int, choices=range(COUNT), default=0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--updates", type=int, default=UPDATES)
    parser.add_argument("--sigma", type=float, default=SIGMA)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    print(train(**vars(args)))


if __name__ == "__main__":
    main()
