# DQN on CartPole (Mini Project 1)

This folder trains a **DQN (Deep Q-Network: Q-learning where Q(s,a) is approximated by a neural network)** on **CartPole-v1**.

Outputs go to `results/`:
- `trained_model.pt`
- `training_metrics.json`
- `learning_curve.png`

## Run (using the shared Python 3.12 venv)

From `c:\Users\sn4177\Desktop\Reinforcement Learning`:

```powershell
.\.venv312\Scripts\python.exe -m pip install -r "Deep QNetwork_Cartpole\mini_project_1_dqn_cartpole\requirements.txt"
.\.venv312\Scripts\python.exe "Deep QNetwork_Cartpole\mini_project_1_dqn_cartpole\train.py"
.\.venv312\Scripts\python.exe "Deep QNetwork_Cartpole\mini_project_1_dqn_cartpole\evaluate.py"
```

# DQN on CartPole: Pole Balancing via Deep Q-Learning

A small, portfolio-ready **reinforcement learning (RL: learning a policy from trial-and-error feedback instead of labeled input-output pairs)** project. It implements **DQN (Deep Q-Network: Q-learning where the action-value function is approximated by a neural network)** on **CartPole-v1** from **Gymnasium (the maintained RL environment API forked from OpenAI Gym)**.

---

## Problem

**CartPole** is a **classic control** task: a cart moves on a track and you apply a horizontal force left or right. A pole is hinged on the cart; the goal is to keep the pole roughly upright. The episode ends if the pole falls too far or the cart leaves bounds.

- **Reward**: +1 each timestep you survive (so **return / episode reward** = number of timesteps balanced, max **500** for CartPole-v1).
- **Success** for this project: mean evaluation return near **500** after training.

---

## Solution (what DQN does)

We want the **Q-function (action-value function: expected discounted sum of future rewards after taking action `a` in state `s` and then behaving optimally)** written \(Q(s,a)\). For **discrete actions (finite choices: left vs right)**, a common parametrization is a network that outputs one scalar per action: **\(Q_\theta(s,\cdot)\)**.

**Bellman optimality equation (recursive relationship saying optimal value equals immediate reward plus discounted optimal future value)** for Q in a **MDP (Markov Decision Process: state, action, transition dynamics, reward; “Markov” means the future depends on the present state, not the full history)**:

\[
Q(s,a) \approx r + \gamma \max_{a'} Q(s', a')
\]

when the next state is \(s'\), immediate reward is \(r\), and **\(\gamma\) (gamma: discount factor, how much you care about far-future reward vs now; here 0.99)** scales future value.

**DQN** approximates this with:

1. **Neural network function approximation (using a net instead of a table because the state is continuous / high-dimensional)** — here state is only 4 numbers, but the same pattern scales to pixels.
2. **Experience replay (storing past transitions in a buffer and training on random minibatches)** — breaks **correlation (non-i.i.d. consecutive samples that would bias SGD)** between consecutive frames and stabilizes updates.
3. **Target network (a slowly updated copy of the Q-network used only for computing the “bootstrap” target)** — reduces **moving target / divergence (chasing a goal that itself changes every gradient step)** compared to bootstrapping from the same net you are actively updating.

Training minimizes **MSE (mean squared error loss between prediction and a scalar target)** between predicted \(Q_\theta(s,a)\) and a one-step target built with the target net.

---

## Repository layout

| Path | Role |
|------|------|
| `train.py` | Creates env + nets + replay buffer; runs **epsilon-greedy (with probability ε take random action for exploration, else greedy Q)** decay; saves `results/trained_model.pt`, `training_metrics.json`, `learning_curve.png`. |
| `evaluate.py` | Loads weights; runs **greedy policy (always argmax Q, no random exploration)** for reporting. |
| `requirements.txt` | Python dependencies. |
| `results/` | Generated artifacts (plot, JSON, weights). Empty except `.gitkeep` until you train. |

---

## Troubleshooting (Windows / Python versions)

If `import torch` fails with **DLL load / initialization** errors, you are likely on a **very new Python (e.g. 3.14)** where **PyTorch (deep learning framework used here)** wheels are still catching up. Fix paths:

- Install **Python 3.10–3.12 (64-bit)** from [python.org](https://www.python.org/downloads/), create a fresh venv, then `pip install -r requirements.txt`.
- Or run the same files on **Google Colab** (stable Python + preinstalled torch stack), then download `results/` for your repo.

---

## How to run (local)

From this folder (`mini_project_1_dqn_cartpole`):

```bash
python -m venv .venv
# Windows PowerShell:
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python train.py
python evaluate.py
```

**Optional flags**

```bash
python train.py --episodes 200 --seed 42
python evaluate.py --episodes 10
python evaluate.py --render   # opens a window; optional
```

### What output to expect

**During `train.py`**

- Early episodes: returns often low (pole drops quickly) — **high variance (noisy episode-to-episode performance)** is normal.
- Around **~150–250 episodes** (rough ballpark; seeds differ): mean of last 50 episodes should climb toward **500**.
- Every 50 episodes you should see a line like:  
  `Episode 50/200 | mean reward (last 50): ...`  
  Numbers should trend **up** over time.

**After training**

- Files appear under `results/`:
  - `trained_model.pt` — **checkpoint (saved tensors + small metadata)**.
  - `training_metrics.json` — per-episode returns for plots / reports.
  - `learning_curve.png` — quick visual proof of learning.

**`evaluate.py`**

- Prints one line per eval episode with return (0–500).
- **Mean return ~500** across 10 episodes ⇒ strong policy.

---

## Weak laptop vs Google Colab

- **CartPole + small MLP** is **lightweight**; **200 episodes often finish in minutes on CPU**. Try local first.
- If you prefer **Colab (cloud notebook with free GPU/CPU)**:
  1. Upload this `mini_project_1_dqn_cartpole` folder (or zip it).
  2. `pip install -r requirements.txt` then `python train.py`.
  3. **Download** `results/*` back to your machine for GitHub / your write-up.
- You do **not** need a huge GPU for this baseline.

---

## How to measure success

| Signal | Interpretation |
|--------|----------------|
| **Learning curve** (`learning_curve.png`) | Returns should **increase** and **plateau** near 500. |
| **Mean eval return** (`evaluate.py`) | **≥ 450–500** over 10 episodes ⇒ solved for practical purposes. |
| **Sample efficiency** | Total env steps ≈ sum of episode lengths; CartPole cap 500/step episode ⇒ order **tens of thousands** of steps when it solves (varies by seed / hyperparams). |

CartPole-v1 is officially “solved” in Gymnasium’s stats sense when a **moving average** of return hits **475** over 100 episodes — your README numbers can cite your own run.

---

## Technical details (spec)

- **State (observation)**: `[cart_pos, cart_vel, pole_angle, pole_angular_vel]` — **4D (four numbers describing configuration and motion)**.
- **Actions**: `{0: push left, 1: push right}` — **discrete (categorical)**.
- **Network**: `4 → 128 → ReLU → 128 → ReLU → 2` (two Q-values).
- **Hyperparameters**: `lr=0.001`, ε from **1.0 → 0.05** linearly over training episodes, replay size **10,000**, batch **32**, **γ = 0.99**, target sync every **500 environment steps** (configurable via `--target-update-every`).

---

## Key insights (good talking points in applications)

1. **Exploration vs exploitation trade-off**: high **ε (epsilon: exploration rate)** early finds data; decay lets the policy **exploit (use what it learned)**.
2. **Replay** reuses old data and reduces **catastrophic interference (new gradients erasing what worked on older situations)** from purely on-policy streams.
3. **Target network** slows the drift of the bootstrap target, often smoothing learning.

---

## Limitations (honest scope for interviews)

- Tabular Q might work here with discretization — the point is to show **function approximation + deep RL training loop**.
- No **raw pixels (image observations)** — would need **CNN (convolutional neural network for spatial patterns)**.
- **Discrete actions only** — robotics often needs **continuous control (e.g., policy gradients / actor-critic)**.

---

## Results (placeholder — fill with your run)

This run produced the following artifacts under `results/`:
- `training_metrics.json`
- `learning_curve.png`

Summary from `results/training_metrics.json`:

- **Episodes**: 200  
- **Approx. environment steps** (sum of episode returns): **16,038**  
- **Best episode return**: **400 / 500**  
- **Mean return (last 50 episodes)**: **186.5 / 500**

Interpretation:
- The agent improved (it can sometimes reach 400 steps), but it **did not fully solve** CartPole yet.
- If you re-run training (or tune hyperparameters), you should aim for a learning curve that plateaus near **500** and a moving average ≥ **475**.

## Plot

![Learning Curve](results/learning_curve.png)
