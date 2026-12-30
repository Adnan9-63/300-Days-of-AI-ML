# Reinforcement Learning (`05_reinforcement_learning`)

Experiments with tabular Temporal-Difference control in discrete Gymnasium environments and function approximation using Deep Q-Networks (DQN) in PyTorch.

## Contents

| Track | Path | Environment / Algorithm | Key Outcome |
| :--- | :--- | :--- | :--- |
| Tabular Off-Policy TD | [tabular/q_learning_cliffwalking.ipynb](tabular/q_learning_cliffwalking.ipynb) | `CliffWalking-v1` — Q-Learning (`alpha=0.5`, `gamma=0.99`, `epsilon=0.1`, 500 episodes) | Learns shortest cliff-edge path (`total reward = -13`, `episode len = 13`) |
| Tabular On-Policy TD | [tabular/sarsa_cliffwalking.ipynb](tabular/sarsa_cliffwalking.ipynb) | `CliffWalking-v1` — SARSA (500 episodes) | Learns safer cliff-avoiding path accounting for epsilon exploration (`total reward = -17`, `episode len = 17`) |
| Deep RL Project | [flappy_bird_dqn/](flappy_bird_dqn/README.md) | `FlappyBird-v0` — DQN (`12 -> 256 -> 2` ReLU), Experience Replay (`100k`), Target Network (`sync=10`) | Reaches `+12.80` best reward at episode `17,948` across 3 logged runs ([runs/flappybirdv0.log](flappy_bird_dqn/runs/flappybirdv0.log)) |

## Dependencies
- `torch`
- `gymnasium`, `flappy-bird-gymnasium`
- `numpy`, `pyyaml`, `pygame`
