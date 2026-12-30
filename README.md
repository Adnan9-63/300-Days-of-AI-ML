# 300 Days of AI & ML

A structured hands-on engineering log for the **300 Days of AI & ML** challenge (started January 5, 2026), tracking progression from NumPy array programming and classical Scikit-Learn pipelines through PyTorch deep learning, from-scratch autograd internals, and reinforcement learning. Standalone production applications live in separate repositories; this repository contains notebooks, learning modules, course assignments, and foundational implementations.

---

## Repository Structure

```text
300-Days-of-AI-ML/
├── 01_numpy/                          # NumPy 100 exercises (Q1-Q27)
├── 02_supervised_learning/            # Regression, classification assignments & CreditWise project
│   ├── assignments/
│   │   ├── 01_house_price/
│   │   ├── 02_employee_turnover/
│   │   ├── 03_iris_classification/
│   │   └── 04_shopsmart_ecommerce/
│   └── projects/creditwise_loan_system/
├── 03_unsupervised_learning/          # Clustering, PCA, Isolation Forest & SmartCart project
│   ├── algorithms/
│   └── projects/smartcart_clustering/
├── 04_deep_learning_pytorch/          # PyTorch fundamentals (01-13), ANN & CNN projects
│   ├── fundamentals/                  # Tensors, autograd, DataLoader, ANN, Optuna, CNN, VGG16, RNN, LSTM
│   │   └── data/                      # fmnist_small.csv (12.70 MB Fashion-MNIST subset)
│   └── projects/
│       ├── ann_datefruit_classification/
│       ├── ann_powerplant_regression/
│       ├── cnn_cats_vs_dogs/
│       └── cnn_cifar10/
├── 05_dl_from_scratch/                # Micrograd autograd engine & DL-from-scratch roadmap
│   └── 01_autograd_engine/
└── 06_reinforcement_learning/         # Tabular RL (Q-Learning, SARSA) & Flappy Bird DQN
    ├── tabular/
    └── flappy_bird_dqn/
```

Module guides:
- [01_numpy/README.md](01_numpy/README.md)
- [02_supervised_learning/README.md](02_supervised_learning/README.md)
- [03_unsupervised_learning/README.md](03_unsupervised_learning/README.md)
- [04_deep_learning_pytorch/README.md](04_deep_learning_pytorch/README.md)
- [05_dl_from_scratch/README.md](05_dl_from_scratch/README.md)
- [06_reinforcement_learning/README.md](06_reinforcement_learning/README.md)

---

## Selected Benchmarks & Verified Results

| Project / Experiment | Module | Model / Method | Dataset | Verified Metric |
| :--- | :--- | :--- | :--- | :--- |
| [CreditWise Loan System](02_supervised_learning/projects/creditwise_loan_system/README.md) | `02_supervised_learning` | Tuned / Pruned Decision Tree (9-model benchmark) | 1,000 rows (`loan_approval_data.csv`) | `0.900` Acc, `0.8507` F1, `0.9500` Recall (5-fold CV F1: `0.912`) |
| [Employee Turnover](02_supervised_learning/assignments/02_employee_turnover/README.md) | `02_supervised_learning` | L1 Lasso Logistic Regression | 1,350 rows (`employee_turnover.csv`) | `87.04%` Acc, `0.8560` F1 |
| [Iris Classification](02_supervised_learning/assignments/03_iris_classification/README.md) | `02_supervised_learning` | Logistic Regression | 150 rows (`iris.csv`) | `96.00%` Acc |
| [House Price Prediction](02_supervised_learning/assignments/01_house_price/README.md) | `02_supervised_learning` | Linear Regression | 2,919 rows (`house_price_prediction.csv`) | `R^2` `0.374`, MAE `\$30,830`, RMSE `\$41,139` |
| [SmartCart Customer Segmentation](03_unsupervised_learning/projects/smartcart_clustering/README.md) | `03_unsupervised_learning` | K-Means + Hierarchical + DBSCAN | 2,240 customers (`smartcart_customers.csv`) | 3 segments (`95%` K-Means/Hierarchical agreement) + 94 DBSCAN outliers (`4.25%`, `eps=3.5`) |
| [DateFruit Classification](04_deep_learning_pytorch/projects/ann_datefruit_classification/ann_classification.ipynb) | `04_deep_learning_pytorch` | PyTorch 3-layer MLP (`64->64->7`, Adam, 100 epochs) | DateFruit (`datefruit_dataset.csv`) | `93.89%` test accuracy |
| [PowerPlant Regression](04_deep_learning_pytorch/projects/ann_powerplant_regression/ann_regression.ipynb) | `04_deep_learning_pytorch` | PyTorch Regression ANN | 9,568 rows (`powerplant_data.csv`) | Test MSE `17.82`, `R^2` `0.9377` |
| [CIFAR-10 Classification](04_deep_learning_pytorch/projects/cnn_cifar10/cnn_cifar10.ipynb) | `04_deep_learning_pytorch` | 3-block PyTorch CNN (10 epochs) | CIFAR-10 | `74.71%` test accuracy |
| [Cats vs. Dogs Classification](04_deep_learning_pytorch/projects/cnn_cats_vs_dogs/cnn_cats_vs_dogs.ipynb) | `04_deep_learning_pytorch` | 6-conv PyTorch CNN (`17.07M` params, BatchNorm, Dropout `0.5`, Kaggle T4) | 25,002 images (`20,001` train / `5,001` val) | `90.26%` best val accuracy (`0.90` Cat / `0.91` Dog F1) |
| [PyTorch Tensor Benchmark](04_deep_learning_pytorch/fundamentals/01_tensors_and_gpu_benchmark.ipynb) | `04_deep_learning_pytorch` | `10,000x10,000` matmul (CPU vs. Colab T4 GPU) | Synthetic | `18.20s` CPU vs. `0.52s` GPU (`35.18x` speedup) |
| [Fashion-MNIST CNN (GPU)](04_deep_learning_pytorch/fundamentals/10_cnn_fashion_mnist.ipynb) | `04_deep_learning_pytorch` | 2-block PyTorch CNN (`Conv2d` + `BatchNorm2d` + `Dropout(0.4)`, 100 ep, Colab GPU) | 60,000 rows (`/content/fashion-mnist_train.csv`) | `92.62%` test accuracy (vs. `88.69%` GPU ANN, `89.08%` Optuna ANN) |
| [LSTM Next-Word Predictor](04_deep_learning_pytorch/fundamentals/13_lstm_next_word_predictor.ipynb) | `04_deep_learning_pytorch` | `Embedding(289,100) -> LSTM(100,150) -> Linear(150,289)` (`Adam`, 50 ep) | Inline 78-line FAQ (`942` sequences) | `95.65%` train accuracy (final loss `4.3819`) |
| [CliffWalking Tabular RL](06_reinforcement_learning/tabular/q_learning_cliffwalking.ipynb) | `06_reinforcement_learning` | Q-Learning vs. SARSA (500 episodes) | Gymnasium `CliffWalking-v1` | Optimal reward `-13` (Q-Learning) vs. safer cliff-avoiding `-17` (SARSA) |
| [Flappy Bird DQN](06_reinforcement_learning/flappy_bird_dqn/README.md) | `06_reinforcement_learning` | Deep Q-Network (`12->256->2`, Experience Replay) | `FlappyBird-v0` | Peak reward `+12.80` at episode `17,948` ([runs/flappybirdv0.log](06_reinforcement_learning/flappy_bird_dqn/runs/flappybirdv0.log)) |

---

## Module-by-Module Breakdown

### 1. NumPy Foundations — [`01_numpy/`](01_numpy/README.md)
- **Key Notebook:** [numpy_100_q01_to_q27.ipynb](01_numpy/numpy_100_q01_to_q27.ipynb)
- **Topics:** Array indexing, slicing, memory footprint calculations, sentinel values, boolean masking, linear algebra (`matmul` / `@`), and integer/float edge cases from `rougier/numpy-100`.
- **Status:** In progress (Q1–Q27 completed out of 100; Q27 demonstrates `ValueError` for negative integer powers in `Z**Z`).

### 2. Supervised Learning — [`02_supervised_learning/`](02_supervised_learning/README.md)
- **Assignments:**
  - [House Price Prediction](02_supervised_learning/assignments/01_house_price/README.md) ([house_price_prediction.ipynb](02_supervised_learning/assignments/01_house_price/house_price_prediction.ipynb)) — Complete
  - [Employee Turnover](02_supervised_learning/assignments/02_employee_turnover/README.md) ([employee_turnover.ipynb](02_supervised_learning/assignments/02_employee_turnover/employee_turnover.ipynb)) — Complete
  - [Iris Classification](02_supervised_learning/assignments/03_iris_classification/README.md) ([iris_classification.ipynb](02_supervised_learning/assignments/03_iris_classification/iris_classification.ipynb)) — Complete
  - [ShopSmart E-Commerce](02_supervised_learning/assignments/04_shopsmart_ecommerce/README.md) ([shop_smart_ecommerce.ipynb](02_supervised_learning/assignments/04_shopsmart_ecommerce/shop_smart_ecommerce.ipynb)) — **In progress** (code and `data/shop_smart_ecommerce.csv` path fixed; notebook execution pending)
- **Minor Project 1:** [CreditWise Loan Approval System](02_supervised_learning/projects/creditwise_loan_system/README.md) ([creditwise_loan_system.ipynb](02_supervised_learning/projects/creditwise_loan_system/creditwise_loan_system.ipynb)) — Complete (`9` models compared with 5-fold CV)

### 3. Unsupervised Learning — [`03_unsupervised_learning/`](03_unsupervised_learning/README.md)
- **Algorithm Notebooks:** [kmeans_blobs.ipynb](03_unsupervised_learning/algorithms/kmeans_blobs.ipynb), [kmeans_iris.ipynb](03_unsupervised_learning/algorithms/kmeans_iris.ipynb), [hierarchical_clustering.ipynb](03_unsupervised_learning/algorithms/hierarchical_clustering.ipynb), [dbscan_clustering.ipynb](03_unsupervised_learning/algorithms/dbscan_clustering.ipynb), [pca_iris.ipynb](03_unsupervised_learning/algorithms/pca_iris.ipynb), and [isolation_forest_thyroid.ipynb](03_unsupervised_learning/algorithms/isolation_forest_thyroid.ipynb) on [thyroid_dataset.csv](03_unsupervised_learning/algorithms/data/thyroid_dataset.csv).
- **Minor Project 2:** [SmartCart Customer Segmentation](03_unsupervised_learning/projects/smartcart_clustering/README.md) ([smartcart_clustering.ipynb](03_unsupervised_learning/projects/smartcart_clustering/smartcart_clustering.ipynb)) — Complete with 7 exported diagnostic plots in [outputs/plots/](03_unsupervised_learning/projects/smartcart_clustering/outputs/plots/).

### 4. Deep Learning with PyTorch — [`04_deep_learning_pytorch/`](04_deep_learning_pytorch/README.md)
- **Fundamentals (`01`–`13`):**
  - Core Mechanics & Training: [01_tensors_and_gpu_benchmark.ipynb](04_deep_learning_pytorch/fundamentals/01_tensors_and_gpu_benchmark.ipynb), [02_autograd.ipynb](04_deep_learning_pytorch/fundamentals/02_autograd.ipynb), [03_training_pipeline.ipynb](04_deep_learning_pytorch/fundamentals/03_training_pipeline.ipynb), [04_nn_module_and_linear_check.ipynb](04_deep_learning_pytorch/fundamentals/04_nn_module_and_linear_check.ipynb), [05_dataset_and_dataloader.ipynb](04_deep_learning_pytorch/fundamentals/05_dataset_and_dataloader.ipynb)
  - Fashion-MNIST & Transfer Learning: [06_ann_fashion_mnist.ipynb](04_deep_learning_pytorch/fundamentals/06_ann_fashion_mnist.ipynb) (`83.25%` on [fmnist_small.csv](04_deep_learning_pytorch/fundamentals/data/fmnist_small.csv)), [07_ann_fashion_mnist_gpu.ipynb](04_deep_learning_pytorch/fundamentals/07_ann_fashion_mnist_gpu.ipynb) (`88.69%`), [08_ann_fashion_mnist_optimized.ipynb](04_deep_learning_pytorch/fundamentals/08_ann_fashion_mnist_optimized.ipynb) (`88.33%`), [09_optuna_hyperparameter_tuning.ipynb](04_deep_learning_pytorch/fundamentals/09_optuna_hyperparameter_tuning.ipynb) (`89.08%`), [10_cnn_fashion_mnist.ipynb](04_deep_learning_pytorch/fundamentals/10_cnn_fashion_mnist.ipynb) (`92.62%`), [11_transfer_learning_fashion_mnist.ipynb](04_deep_learning_pytorch/fundamentals/11_transfer_learning_fashion_mnist.ipynb) (VGG16, partial Colab run)
  - Sequence Models: [12_rnn_qa_system.ipynb](04_deep_learning_pytorch/fundamentals/12_rnn_qa_system.ipynb) and [13_lstm_next_word_predictor.ipynb](04_deep_learning_pytorch/fundamentals/13_lstm_next_word_predictor.ipynb) (`95.65%` train accuracy)
- **Projects:** DateFruit MLP classification ([ann_classification.ipynb](04_deep_learning_pytorch/projects/ann_datefruit_classification/ann_classification.ipynb)), Combined Cycle Power Plant regression ([ann_regression.ipynb](04_deep_learning_pytorch/projects/ann_powerplant_regression/ann_regression.ipynb)), CIFAR-10 CNN ([cnn_cifar10.ipynb](04_deep_learning_pytorch/projects/cnn_cifar10/cnn_cifar10.ipynb)), and Cats vs. Dogs CNN ([cnn_cats_vs_dogs.ipynb](04_deep_learning_pytorch/projects/cnn_cats_vs_dogs/cnn_cats_vs_dogs.ipynb)).
- **Status:** Complete 13-notebook fundamentals track and 4 projects (`06`/`11` use Colab/cwd paths for `fmnist_small.csv`, `07`–`10`/`12` use Colab `/content/...` CSV paths, and `11` evaluation cells remain unexecuted).

### 5. Deep Learning From Scratch — [`05_dl_from_scratch/`](05_dl_from_scratch/README.md)
- **Key Notebook:** [micrograd_from_scratch.ipynb](05_dl_from_scratch/01_autograd_engine/micrograd_from_scratch.ipynb)
- **Topics:** Numerical derivatives, scalar `Value` nodes with parent pointers (`_prev`), operator tracking (`_op`), and Graphviz DAG rendering.
- **Status:** In progress — forward pass and Graphviz computation graph complete; `_backward`, topological sort `backward()`, `tanh`, and `Neuron`/`Layer`/`MLP` modules next. Roadmap stages `02`–`07` are documented in [`05_dl_from_scratch/README.md`](05_dl_from_scratch/README.md).

### 6. Reinforcement Learning — [`06_reinforcement_learning/`](06_reinforcement_learning/README.md)
- **Tabular RL:** [q_learning_cliffwalking.ipynb](06_reinforcement_learning/tabular/q_learning_cliffwalking.ipynb) and [sarsa_cliffwalking.ipynb](06_reinforcement_learning/tabular/sarsa_cliffwalking.ipynb) on Gymnasium `CliffWalking-v1`.
- **Flappy Bird DQN:** [flappy_bird_dqn/](06_reinforcement_learning/flappy_bird_dqn/README.md) — modular PyTorch implementation across [agent.py](06_reinforcement_learning/flappy_bird_dqn/agent.py), [dqn.py](06_reinforcement_learning/flappy_bird_dqn/dqn.py), [experience_replay.py](06_reinforcement_learning/flappy_bird_dqn/experience_replay.py), [game_flappy_bird.py](06_reinforcement_learning/flappy_bird_dqn/game_flappy_bird.py), and [parameters.yaml](06_reinforcement_learning/flappy_bird_dqn/parameters.yaml).
- **Status:** Complete through 17,948+ logged training episodes.

---

## Setup & Reproducibility

### Local Environment
Tested on Python 3.13 (Conda / virtual environment):

```bash
git clone https://github.com/Adnan9-63/300-Days-of-AI-ML.git
cd 300-Days-of-AI-ML

python -m venv .venv
# Linux / macOS: source .venv/bin/activate
# Windows PowerShell: .venv\Scripts\Activate.ps1

pip install numpy pandas scikit-learn matplotlib seaborn scipy kneed graphviz pyyaml jupyterlab
```

Install PyTorch (with CUDA if a compatible GPU is available) via the official selector at [pytorch.org](https://pytorch.org/get-started/locally/), plus `torchvision` for CIFAR-10 and `gymnasium flappy-bird-gymnasium pygame` for the RL module, then run `jupyter lab`.

### Data & Model Checkpoints Policy
- **Small & Subset CSVs:** Tracked inside each experiment's `data/` directory (including [fmnist_small.csv](04_deep_learning_pytorch/fundamentals/data/fmnist_small.csv), `12.70 MB`) so datasets live alongside their modules. Note that Colab-authored PyTorch fundamentals notebooks (`06`–`10`, `11`, `12`) still contain `/content/...` or cwd CSV paths in code cells.
- **Large / External Datasets:** Excluded via [.gitignore](.gitignore) or hosted externally: CIFAR-10 auto-downloads via `torchvision.datasets.CIFAR10(root="./data")` when running [cnn_cifar10.ipynb](04_deep_learning_pytorch/projects/cnn_cifar10/cnn_cifar10.ipynb); [cnn_cats_vs_dogs.ipynb](04_deep_learning_pytorch/projects/cnn_cats_vs_dogs/cnn_cats_vs_dogs.ipynb) targets Kaggle's `/kaggle/input/datasets/shaunthesheep/microsoft-catsvsdogs-dataset` directory; and Colab notebooks `07`–`10` / `12` reference external CSVs (`fashion-mnist_train.csv` and `100_Unique_QA_Dataset.csv`).
- **Trained Weights:** Model weights (`*.pt`, `*.pth`, `*.onnx`) are gitignored, whereas training text logs such as [runs/flappybirdv0.log](06_reinforcement_learning/flappy_bird_dqn/runs/flappybirdv0.log) stay tracked.

---

## Author

**Md Adnan** — GitHub: [https://github.com/Adnan9-63](https://github.com/Adnan9-63) | LinkedIn: [https://www.linkedin.com/in/md-adnan96](https://www.linkedin.com/in/md-adnan96)
