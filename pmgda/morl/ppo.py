"""PPO primitives used by the fixed-step LibMOON reproduction."""

import torch
from torch import nn


class PGMorlActorCritic(nn.Module):
    def __init__(
        self, observation_dimension, action_low, action_high, objective_dimension, hidden=64
    ):
        super().__init__()
        low = torch.tensor(action_low, dtype=torch.float32)
        high = torch.tensor(action_high, dtype=torch.float32)
        if (
            low.ndim != 1
            or low.shape != high.shape
            or not torch.isfinite(low).all()
            or not torch.isfinite(high).all()
            or not (high > low).all()
        ):
            raise ValueError("Finite ordered actuator bounds required")
        self.actor = nn.Sequential(
            nn.Linear(observation_dimension, hidden),
            nn.Tanh(),
            nn.Linear(hidden, hidden),
            nn.Tanh(),
            nn.Linear(hidden, len(low)),
        )
        self.critic = nn.Sequential(
            nn.Linear(observation_dimension, hidden),
            nn.Tanh(),
            nn.Linear(hidden, hidden),
            nn.Tanh(),
            nn.Linear(hidden, objective_dimension),
        )
        self.log_std = nn.Parameter(torch.full((len(low),), -0.5))
        self.register_buffer("action_scale", (high - low) / 2)
        self.register_buffer("action_bias", (high + low) / 2)

    def action(self, latent):
        return self.action_bias + self.action_scale * latent.tanh()


def vector_gae(rewards, values, next_values, terminated, ended, gamma, lam):
    """Bootstrap TimeLimit final observations, never recurse across resets.

    Arrays are T x N x M, masks T x N. True termination has zero bootstrap;
    truncation keeps V(final_obs), while both endings stop the GAE recursion.
    """
    advantages = torch.zeros_like(rewards)
    following = torch.zeros_like(rewards[0])
    for t in reversed(range(len(rewards))):
        delta = rewards[t] + gamma * (~terminated[t]).unsqueeze(-1) * next_values[t] - values[t]
        following = delta + gamma * lam * (~ended[t]).unsqueeze(-1) * following
        advantages[t] = following
    return advantages, advantages + values


def clipped_policy_loss(log_ratio, vector_advantages, preference, clip):
    # Scalarize advantages first, then apply PPO clipping once per transition.
    advantage = vector_advantages @ preference
    ratio = log_ratio.exp()
    return -torch.minimum(ratio * advantage, ratio.clamp(1 - clip, 1 + clip) * advantage).mean()


def log_density(model, x, latent):
    # Both policies apply the same invertible action transform. Its Jacobian
    # and the Gaussian constant cancel in the PPO log probability ratio.
    z = (latent - model.actor(x)) / model.log_std.exp()
    return -0.5 * z.square().sum(-1) - model.log_std.sum()
