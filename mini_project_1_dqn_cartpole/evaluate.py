"""
evaluate.py — evaluate the trained DQN policy (greedy argmax) on CartPole-v1
"""

from __future__ import annotations

import argparse
from pathlib import Path

import gymnasium as gym
import numpy as np
import torch

from train import DQN, RESULTS_DIR


def evaluate(episodes: int = 10, model_path: Path | None = None, render: bool = False, seed: int = 123) -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    path = model_path or (RESULTS_DIR / "trained_model.pt")
    if not path.is_file():
        raise FileNotFoundError(f"Missing {path}. Train first: python train.py")

    try:
        ckpt = torch.load(path, map_location=device, weights_only=False)
    except TypeError:
        ckpt = torch.load(path, map_location=device)

    state_dim = int(ckpt["state_dim"])
    action_dim = int(ckpt["action_dim"])
    model = DQN(state_dim, action_dim).to(device)
    model.load_state_dict(ckpt["policy_state_dict"])
    model.eval()

    env = gym.make("CartPole-v1", render_mode="human" if render else None)
    returns: list[float] = []

    for ep in range(episodes):
        obs, _ = env.reset(seed=seed + ep)
        terminated = truncated = False
        total = 0.0
        while not (terminated or truncated):
            with torch.no_grad():
                q = model(torch.as_tensor(obs, dtype=torch.float32, device=device).unsqueeze(0))
                action = int(q.argmax(dim=1).item())
            obs, r, terminated, truncated, _ = env.step(action)
            total += float(r)
        returns.append(total)
        print(f"Eval episode {ep+1}/{episodes} | return: {total:.0f}")

    env.close()
    print(f"\nMean return over {episodes} episodes: {float(np.mean(returns)):.1f} (max 500)")


def main() -> None:
    p = argparse.ArgumentParser(description="Evaluate DQN on CartPole-v1")
    p.add_argument("--episodes", type=int, default=10)
    p.add_argument("--model", type=str, default="")
    p.add_argument("--render", action="store_true")
    args = p.parse_args()

    model_path = Path(args.model) if args.model else None
    evaluate(episodes=args.episodes, model_path=model_path, render=args.render)


if __name__ == "__main__":
    main()

"""
evaluate.py — load saved weights and measure greedy (no exploration) performance

What this file does:
- Rebuilds the same DQN architecture as training.
- Loads policy weights from results/trained_model.pt.
- Runs several episodes with epsilon = 0 (pure exploitation: always pick argmax_a Q(s,a)).
- Prints per-episode returns and a mean — this is how you "score" the agent after training.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import gymnasium as gym
import numpy as np
import torch

ROOT = Path(__file__).resolve().parent
RESULTS_DIR = ROOT / "results"
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from train import DQN  # noqa: E402 — reuse same architecture class


def evaluate(
    episodes: int = 10,
    model_path: Path | None = None,
    render_mode: str | None = None,
    seed: int = 123,
) -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    path = model_path or (RESULTS_DIR / "trained_model.pt")
    if not path.is_file():
        raise FileNotFoundError(
            f"Missing model at {path}. Train first: python train.py"
        )

    try:
        ckpt = torch.load(path, map_location=device, weights_only=False)
    except TypeError:
        ckpt = torch.load(path, map_location=device)
    state_dim = int(ckpt["state_dim"])
    action_dim = int(ckpt["action_dim"])

    net = DQN(state_dim, action_dim).to(device)
    net.load_state_dict(ckpt["policy_state_dict"])
    net.eval()

    env = gym.make("CartPole-v1", render_mode=render_mode)
    returns: list[float] = []

    for ep in range(episodes):
        obs, _ = env.reset(seed=seed + ep)
        terminated = truncated = False
        total = 0.0
        while not (terminated or truncated):
            with torch.no_grad():
                q = net(torch.as_tensor(obs, dtype=torch.float32, device=device).unsqueeze(0))
                action = int(q.argmax(dim=1).item())
            obs, r, terminated, truncated, _ = env.step(action)
            total += float(r)
        returns.append(total)
        print(f"Eval episode {ep + 1}/{episodes} | return: {total:.0f}")

    env.close()
    print(f"\nMean return over {episodes} episodes: {float(np.mean(returns)):.1f} (max 500 on CartPole-v1)")


def main() -> None:
    p = argparse.ArgumentParser(description="Evaluate trained DQN on CartPole-v1")
    p.add_argument("--episodes", type=int, default=10)
    p.add_argument("--model", type=str, default="", help="Path to trained_model.pt (default: results/trained_model.pt)")
    p.add_argument("--render", action="store_true", help="Open a window (human rendering)")
    args = p.parse_args()

    model_path = Path(args.model) if args.model else None
    render_mode = "human" if args.render else None
    evaluate(episodes=args.episodes, model_path=model_path, render_mode=render_mode)


if __name__ == "__main__":
    main()
