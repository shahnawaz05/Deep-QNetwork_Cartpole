"""
train.py — DQN training loop for CartPole-v1

Beginner-friendly summary (advanced terms explained inline):

- DQN (Deep Q-Network: Q-learning with a neural net approximating Q(s,a)) learns the value of each
  action in each state, then acts greedily with occasional exploration.
- Experience replay (buffer of past transitions sampled randomly) stabilizes learning.
- Target network (a slowly updated copy of the Q-network) stabilizes the bootstrapped target.

Outputs (after a successful run):
- results/trained_model.pt
- results/training_metrics.json
- results/learning_curve.png
"""

from __future__ import annotations

import argparse
import json
import os
import random
from collections import deque
from pathlib import Path

import gymnasium as gym
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim


ROOT = Path(__file__).resolve().parent
RESULTS_DIR = ROOT / "results"


class DQN(nn.Module):
    def __init__(self, state_dim: int, action_dim: int) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(state_dim, 128),
            nn.ReLU(),
            nn.Linear(128, 128),
            nn.ReLU(),
            nn.Linear(128, action_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def train_dqn(
    episodes: int = 200,
    lr: float = 1e-3,
    gamma: float = 0.99,
    buffer_size: int = 10_000,
    batch_size: int = 32,
    epsilon_start: float = 1.0,
    epsilon_end: float = 0.05,
    target_update_every: int = 500,  # env-steps
    seed: int = 42,
) -> list[float]:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    env = gym.make("CartPole-v1")
    env.reset(seed=seed)
    env.action_space.seed(seed)

    state_dim = env.observation_space.shape[0]
    action_dim = int(env.action_space.n)

    policy = DQN(state_dim, action_dim).to(device)
    target = DQN(state_dim, action_dim).to(device)
    target.load_state_dict(policy.state_dict())
    target.eval()

    opt = optim.Adam(policy.parameters(), lr=lr)
    loss_fn = nn.MSELoss()

    replay: deque[tuple[np.ndarray, int, float, np.ndarray, bool]] = deque(maxlen=buffer_size)

    eps = epsilon_start
    eps_decay = (epsilon_start - epsilon_end) / max(episodes - 1, 1)

    episode_returns: list[float] = []
    global_step = 0

    for ep in range(episodes):
        obs, _ = env.reset()
        terminated = truncated = False
        total = 0.0

        while not (terminated or truncated):
            if random.random() < eps:
                action = env.action_space.sample()
            else:
                with torch.no_grad():
                    q = policy(torch.as_tensor(obs, dtype=torch.float32, device=device).unsqueeze(0))
                    action = int(q.argmax(dim=1).item())

            next_obs, r, terminated, truncated, _ = env.step(action)
            done = terminated or truncated
            total += float(r)
            global_step += 1

            replay.append((obs.copy(), int(action), float(r), next_obs.copy(), bool(done)))
            obs = next_obs

            if global_step % target_update_every == 0:
                target.load_state_dict(policy.state_dict())

            if len(replay) >= batch_size:
                batch = random.sample(replay, batch_size)
                states = torch.as_tensor(np.stack([b[0] for b in batch]), dtype=torch.float32, device=device)
                actions = torch.as_tensor([b[1] for b in batch], dtype=torch.int64, device=device)
                rewards = torch.as_tensor([b[2] for b in batch], dtype=torch.float32, device=device)
                next_states = torch.as_tensor(np.stack([b[3] for b in batch]), dtype=torch.float32, device=device)
                dones = torch.as_tensor([b[4] for b in batch], dtype=torch.float32, device=device)

                with torch.no_grad():
                    next_q = target(next_states).max(dim=1).values
                    y = rewards + gamma * next_q * (1.0 - dones)

                q_sa = policy(states).gather(1, actions.unsqueeze(1)).squeeze(1)
                loss = loss_fn(q_sa, y)

                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()

        episode_returns.append(total)
        eps = max(epsilon_end, eps - eps_decay)

        if (ep + 1) % 50 == 0:
            tail = episode_returns[-50:]
            print(f"Episode {ep+1}/{episodes} | mean return (last 50): {float(np.mean(tail)):.1f}")

    env.close()

    torch.save(
        {
            "policy_state_dict": policy.state_dict(),
            "state_dim": state_dim,
            "action_dim": action_dim,
        },
        RESULTS_DIR / "trained_model.pt",
    )

    (RESULTS_DIR / "training_metrics.json").write_text(
        json.dumps(
            {
                "episode_rewards": episode_returns,
                "episodes": episodes,
                "lr": lr,
                "gamma": gamma,
                "buffer_size": buffer_size,
                "batch_size": batch_size,
                "epsilon_start": epsilon_start,
                "epsilon_end": epsilon_end,
                "target_update_every_env_steps": target_update_every,
                "device": str(device),
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    plt.figure(figsize=(10, 5))
    plt.plot(episode_returns, label="Episode return")
    plt.axhline(500, color="r", linestyle="--", label="Max (500)")
    plt.xlabel("Episode")
    plt.ylabel("Return")
    plt.title("DQN on CartPole-v1")
    plt.legend()
    plt.tight_layout()
    plt.savefig(RESULTS_DIR / "learning_curve.png", dpi=150)
    plt.close()

    print(f"\nSaved: {RESULTS_DIR / 'trained_model.pt'}")
    print(f"Saved: {RESULTS_DIR / 'training_metrics.json'}")
    print(f"Saved: {RESULTS_DIR / 'learning_curve.png'}")

    return episode_returns


def main() -> None:
    p = argparse.ArgumentParser(description="Train DQN on CartPole-v1")
    p.add_argument("--episodes", type=int, default=200)
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()

    os.chdir(ROOT)
    train_dqn(episodes=args.episodes, seed=args.seed)


if __name__ == "__main__":
    main()
