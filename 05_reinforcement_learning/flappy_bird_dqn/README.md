# Flappy Bird AI Agent — Deep Q-Network (DQN)

PyTorch Deep Q-Network (DQN) agent trained on `FlappyBird-v0` (`flappy-bird-gymnasium`) using Experience Replay and a periodically synchronized target network.

![Python](https://img.shields.io/badge/Python-3.13-blue?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-DQN-ee4c2c?logo=pytorch&logoColor=white)
![Gymnasium](https://img.shields.io/badge/Gymnasium-FlappyBird--v0-green)

---

## Overview

Implemented across modular Python files following Mnih et al. (2015):
- **Policy & Target DQNs** (`dqn.py`): `12 -> 256 (ReLU) -> 2` MLP estimating Q-values for actions `0` (no flap) and `1` (flap).
- **Experience Replay** (`experience_replay.py`): `deque(maxlen=100000)` FIFO buffer sampling `32`-transition mini-batches to decorrelate sequential frames.
- **Target Network Sync:** Target weights copy from policy weights every `10` steps.
- **Epsilon-Greedy Exploration:** Decays multiplicatively (`0.9995` per episode) from `1.0` down to a `0.05` floor.

---

## Network & Training Loop

```text
FlappyBird-v0 Environment
   state (12 floats) ──► Policy DQN (12 -> 256 -> 2, ReLU) ──► epsilon-greedy action (0 or 1)
                              │                                       │
                              ▼                                       ▼
                        Adam optimize ◄── sample batch (32) ◄── ReplayMemory (100k)
                              │
                              ▼ (every 10 steps)
                        Target DQN (12 -> 256 -> 2)
```

Bellman MSE loss minimized per mini-batch:

$$L = \frac{1}{N}\sum_{i}\left(Q_{\text{policy}}(s_i, a_i) - \left[r_i + \gamma \cdot (1 - \text{done}_i) \cdot \max_{a'} Q_{\text{target}}(s'_i, a')\right]\right)^2$$

---

## Verified Training Progression ([`runs/flappybirdv0.log`](runs/flappybirdv0.log))

The checked-in training log records three sessions, improving from random baseline failures to a peak reward of **`+12.80` at episode `17,948`**:

| Session | Episode | Logged Best Reward | Milestone |
| :--- | :--- | :--- | :--- |
| Run 1 | `1` | `-6.30` | Initial random exploration |
| Run 1 | `1,362` | `+0.30` | First positive cumulative reward |
| Run 2 | `1` | `-6.30` | Session restart |
| Run 2 | `1,537` | `+0.30` | Passing early pipes |
| Run 2 | `2,326` | `+2.70` | Sustained multi-pipe navigation |
| Run 2 | `3,848` | `+6.60` | Consistent obstacle clearance |
| Run 2 | `5,740` | `+6.80` | Run 2 peak |
| Run 3 | `1` | `-6.90` | Extended training session |
| Run 3 | `10,485` | `+9.20` | Breaking Run 2 ceiling |
| Run 3 | `12,892` | `+11.90` | Long survival runs |
| Run 3 | `16,779` | `+12.20` | Approaching peak score |
| **Run 3** | **`17,948`** | **`+12.80`** | **Highest logged reward (`12.799999999999953`)** |

---

## Project Structure

```text
flappy_bird_dqn/
├── agent.py                 # Training & evaluation CLI entry point
├── dqn.py                   # PyTorch DQN network (12 -> 256 -> 2)
├── experience_replay.py     # FIFO deque replay buffer
├── game_flappy_bird.py      # Manual keyboard play script (Spacebar = flap)
├── parameters.yaml          # Hyperparameter config (flappybirdv0)
├── architecture.md          # Design notes
├── runs/
│   ├── flappybirdv0.log     # Tracked training reward log
│   └── flappybirdv0.pt      # Best policy checkpoint (gitignored; generated locally)
└── README.md
```

---

## Usage

```bash
git clone https://github.com/Adnan9-63/300-Days-of-AI-ML.git
cd 300-Days-of-AI-ML/05_reinforcement_learning/flappy_bird_dqn

pip install gymnasium flappy-bird-gymnasium torch pyyaml pygame
```

- **Train (`Ctrl+C` to stop):** `python agent.py flappybirdv0 --train`
- **Watch trained agent play** (requires local `runs/flappybirdv0.pt` from training): `python agent.py flappybirdv0`
- **Play manually (Spacebar to flap):** `python game_flappy_bird.py`

*(Note: Model checkpoints `runs/*.pt` are excluded via root [.gitignore](../../.gitignore), while [`runs/flappybirdv0.log`](runs/flappybirdv0.log) is tracked in Git.)*

---

## Hyperparameters ([`parameters.yaml`](parameters.yaml))

| Key | Value | Purpose |
| :--- | :--- | :--- |
| `env_id` | `FlappyBird-v0` | Gymnasium environment ID |
| `alpha` | `0.001` | Adam learning rate |
| `gamma` | `0.99` | Future reward discount factor |
| `epsilon_init` | `1` | Starting exploration probability |
| `epsilon_min` | `0.05` | Minimum exploration floor |
| `epsilon_decay` | `0.9995` | Per-episode decay multiplier |
| `replay_memory_size` | `100000` | Replay buffer capacity |
| `mini_batch_size` | `32` | Gradient step batch size |
| `network_sync_rate` | `10` | Steps between policy -> target weight sync |
| `reward_threshold` | `1000` | Per-episode reward cap |

---

## References
- Mnih, V., et al. (2015). [*Human-level control through deep reinforcement learning*](https://www.nature.com/articles/nature14236). Nature, 518(7540), 529–533.
- [Gymnasium Documentation](https://gymnasium.faraday.ai/)
- [Flappy Bird Gymnasium](https://github.com/markub3327/flappy-bird-gymnasium)
