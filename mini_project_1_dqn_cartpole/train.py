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

"""
train.py — DQN training loop for CartPole-v1

What this file does (high level):
- Builds the CartPole environment (Markov Decision Process / MDP: states, actions, transitions, rewards).
- Creates two identical neural nets: a policy network (updated every step) and a target network
  (a slower-moving copy used to compute "bootstrap" targets — this is classic DQN stabilization).
- Collects (state, action, reward, next_state, done) tuples into a replay buffer and samples
  random mini-batches from it (experience replay breaks correlation between consecutive samples).
- Minimizes MSE between predicted Q(s,a) and a one-step Bellman backup target.
- Logs rewards, saves weights + metrics + a learning-curve plot under results/.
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


# ---------------------------------------------------------------------------
# Project paths (works no matter which directory you launch the script from)
# ---------------------------------------------------------------------------
ROOT = Path(__file__).resolve().parent
RESULTS_DIR = ROOT / "results"


class DQN(nn.Module):
    """
    A small Multi-Layer Perceptron (MLP: fully-connected feedforward network) that maps a state
    vector to one scalar per discrete action — those scalars are Q-value estimates.
    """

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


def soft_copy_weights(source: nn.Module, target: nn.Module) -> None:
    """Hard sync: copy all parameters from source → target (standard DQN target update)."""
    target.load_state_dict(source.state_dict())


def train_dqn(
    episodes: int = 200,
    lr: float = 0.001,
    gamma: float = 0.99,
    buffer_size: int = 10_000,
    batch_size: int = 32,
    epsilon_start: float = 1.0,
    epsilon_end: float = 0.05,
    target_update_every: int = 500,
    seed: int | None = 42,
) -> list[float]:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    if seed is not None:
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    env = gym.make("CartPole-v1")
    if seed is not None:
        env.reset(seed=seed)
        env.action_space.seed(seed)

    state_dim = env.observation_space.shape[0]
    action_dim = int(env.action_space.n)

    policy_net = DQN(state_dim, action_dim).to(device)
    target_net = DQN(state_dim, action_dim).to(device)
    soft_copy_weights(policy_net, target_net)
    target_net.eval()

    optimizer = optim.Adam(policy_net.parameters(), lr=lr)
    loss_fn = nn.MSELoss()

    replay: deque[tuple[np.ndarray, int, float, np.ndarray, bool]] = deque(maxlen=buffer_size)
    episode_rewards: list[float] = []
    global_step = 0

    epsilon = epsilon_start
    eps_decay_per_episode = (epsilon_start - epsilon_end) / max(episodes - 1, 1)

    for episode in range(episodes):
        obs, _ = env.reset()
        episode_reward = 0.0
        terminated = truncated = False

        while not (terminated or truncated):
            # Epsilon-greedy policy: random action with prob epsilon (exploration),
            # else greedy w.r.t. Q (exploitation).
            if random.random() < epsilon:
                action = env.action_space.sample()
            else:
                with torch.no_grad():
                    q = policy_net(torch.as_tensor(obs, dtype=torch.float32, device=device).unsqueeze(0))
                    action = int(q.argmax(dim=1).item())

            next_obs, reward, terminated, truncated, _ = env.step(action)
            done = terminated or truncated
            episode_reward += float(reward)
            global_step += 1

            replay.append((obs.copy(), int(action), float(reward), next_obs.copy(), bool(done)))
            obs = next_obs

            if global_step % target_update_every == 0:
                soft_copy_weights(policy_net, target_net)

            if len(replay) >= batch_size:
                batch = random.sample(replay, batch_size)
                states = torch.as_tensor(
                    np.stack([b[0] for b in batch]), dtype=torch.float32, device=device
                )
                actions = torch.as_tensor([b[1] for b in batch], dtype=torch.int64, device=device)
                rewards = torch.as_tensor([b[2] for b in batch], dtype=torch.float32, device=device)
                next_states = torch.as_tensor(
                    np.stack([b[3] for b in batch]), dtype=torch.float32, device=device
                )
                dones = torch.as_tensor([b[4] for b in batch], dtype=torch.float32, device=device)

                with torch.no_grad():
                    next_q = target_net(next_states).max(dim=1).values
                    targets = rewards + gamma * next_q * (1.0 - dones)

                current_q = policy_net(states).gather(1, actions.unsqueeze(1)).squeeze(1)
                loss = loss_fn(current_q, targets)

                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()

        episode_rewards.append(episode_reward)
        epsilon = max(epsilon_end, epsilon - eps_decay_per_episode)

        if (episode + 1) % 50 == 0:
            tail = episode_rewards[-50:]
            print(f"Episode {episode + 1}/{episodes} | mean reward (last 50): {float(np.mean(tail)):.1f}")

    env.close()

    # Final sync so saved weights match the network used for last-step targets in a clean way
    soft_copy_weights(policy_net, target_net)

    model_path = RESULTS_DIR / "trained_model.pt"
    torch.save(
        {
            "policy_state_dict": policy_net.state_dict(),
            "target_state_dict": target_net.state_dict(),
            "state_dim": state_dim,
            "action_dim": action_dim,
        },
        model_path,
    )

    metrics = {
        "episode_rewards": episode_rewards,
        "episodes": episodes,
        "lr": lr,
        "gamma": gamma,
        "buffer_size": buffer_size,
        "batch_size": batch_size,
        "epsilon_start": epsilon_start,
        "epsilon_end": epsilon_end,
        "target_update_every_env_steps": target_update_every,
        "device": str(device),
    }
    with open(RESULTS_DIR / "training_metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    plt.figure(figsize=(10, 5))
    plt.plot(episode_rewards, label="Episode return (sum of rewards)")
    plt.axhline(500, color="r", linestyle="--", label="CartPole-v1 max return")
    plt.xlabel("Episode")
    plt.ylabel("Return")
    plt.title("DQN on CartPole-v1")
    plt.legend()
    plt.tight_layout()
    plt.savefig(RESULTS_DIR / "learning_curve.png", dpi=150)
    plt.close()

    print(f"\nSaved: {model_path}")
    print(f"Saved: {RESULTS_DIR / 'training_metrics.json'}")
    print(f"Saved: {RESULTS_DIR / 'learning_curve.png'}")

    return episode_rewards


def main() -> None:
    parser = argparse.ArgumentParser(description="Train DQN on CartPole-v1")
    parser.add_argument("--episodes", type=int, default=200)
    parser.add_argument("--lr", type=float, default=0.001)
    parser.add_argument("--gamma", type=float, default=0.99)
    parser.add_argument("--buffer-size", type=int, default=10_000)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--target-update-every", type=int, default=500, help="Env steps between target net hard updates")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    os.chdir(ROOT)
    train_dqn(
        episodes=args.episodes,
        lr=args.lr,
        gamma=args.gamma,
        buffer_size=args.buffer_size,
        batch_size=args.batch_size,
        target_update_every=args.target_update_every,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
