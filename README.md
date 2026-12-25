# Deep-QNetwork_Cartpole

![Python](https://img.shields.io/badge/python-3.10%2B-blue)
![License](https://img.shields.io/badge/license-MIT-lightgrey)

A minimal Deep Q-Network in PyTorch for Gymnasium's CartPole-v1: experience replay, a target network and ε greedy exploration, in about 200 lines. It is the value based counterpart of [PPO_Cartpole](https://github.com/shahnawaz05/PPO_Cartpole). [DQN_LunarLander](https://github.com/shahnawaz05/DQN_LunarLander) applies DQN to a harder task.

![Episode return during training](results/learning_curve.png)

## Results

One training run of 200 episodes (16,038 environment steps).

| Measure | Value |
|---|:-:|
| Best episode return | 400 / 500 |
| Mean return, last 50 episodes | 186.5 |
| Greedy evaluation, 20 episodes | 123.8 / 500 |

200 episodes is not enough for this setup: the agent learns to balance for up to 400 steps but does not reach the usual "solved" level of a 475 average. [PPO_Cartpole](https://github.com/shahnawaz05/PPO_Cartpole), trained for 200,000 steps, solves it.

## Method

- **Network** ([`train.py`](train.py)): MLP 4 → 128 → 128 → 2 with ReLU.
- **Replay**: 10,000 transitions, minibatches of 32.
- **Targets**: a target network copied every 500 environment steps, γ = 0.99, MSE loss, Adam at 1e-3.
- **Exploration**: ε greedy, decaying linearly from 1.0 to 0.05 over the run.

## Running it

```bash
pip install -r requirements.txt
python train.py --episodes 200    # writes results/
python evaluate.py                # greedy evaluation, add --render to watch
```

## Repository

```
train.py        Q network, replay buffer and the training loop
evaluate.py     greedy evaluation of a saved model
results/        trained model, training metrics, learning curve
```

## License

MIT

Shah Nawaz Ali Asghar · shahnawazaliasghar@gmail.com
