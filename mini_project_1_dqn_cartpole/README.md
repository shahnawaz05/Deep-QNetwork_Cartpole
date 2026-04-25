# DQN on CartPole-v1

Deep Q-Network (**DQN (Deep Q-Network: Q-learning where \(Q(s,a)\) is approximated by a neural network)**) for the **CartPole-v1** control task (Gymnasium).

## Environment

- **State (observation)**: `[cart_pos, cart_vel, pole_angle, pole_angular_vel]` (4 floats)
- **Actions**: `{0: push left, 1: push right}` (2 discrete actions)
- **Reward**: +1 per timestep balanced (max episode return **500**)

## Method (DQN)

- Learn **\(Q(s,a)\) (action-value function: expected discounted future reward)** with a small MLP.
- **Experience replay (random minibatches from a buffer of past transitions)**.
- **Target network (a delayed copy used to compute bootstrap targets)**.
- **Epsilon-greedy (exploration policy: random action with probability \(\epsilon\))** with decay.

Network: `4 → 128 → 128 → 2` (ReLU activations)  
Defaults: `lr=1e-3`, `gamma=0.99`, replay `10,000`, batch `32`, \(\epsilon\): `1.0 → 0.05`.

## Install

```bash
pip install -r requirements.txt
```

## Run

Train:

```bash
python train.py
```

Evaluate (greedy argmax policy):

```bash
python evaluate.py
```

## Outputs

Training writes to `results/`:
- `trained_model.pt`
- `training_metrics.json`
- `learning_curve.png`

## Results

From `results/training_metrics.json`:

- **Episodes**: 200  
- **Approx. environment steps** (sum of episode returns): **16,038**  
- **Best episode return**: **400 / 500**  
- **Mean return (last 50 episodes)**: **186.5 / 500**

This run shows learning progress but does **not** fully solve CartPole yet (a common “solved” criterion is a moving average return ≥ **475**).

## Plot

![Learning Curve](results/learning_curve.png)
