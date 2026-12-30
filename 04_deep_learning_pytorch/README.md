# Deep Learning with PyTorch (`04_deep_learning_pytorch`)

PyTorch fundamentals (`01`–`13`) and neural network projects spanning tabular MLPs, CNNs, transfer learning, RNNs, and LSTMs. All notebooks in this module are implemented strictly in **PyTorch** (`torch`, `torch.nn`, `torch.optim`, `torch.utils.data`, `torchvision`).

## Fundamentals (`fundamentals/`)

Complete 13-notebook progression covering core tensor operations, autograd, `nn.Module`, custom datasets, Fashion-MNIST baselines/tuning/CNNs, transfer learning, and sequence models:

| # | Notebook | Dataset / Input | Architecture & Key Concepts | Verified Output / Status |
| :--- | :--- | :--- | :--- | :--- |
| `01` | [01_tensors_and_gpu_benchmark.ipynb](fundamentals/01_tensors_and_gpu_benchmark.ipynb) | Synthetic tensors | Tensor ops, memory aliasing vs. `.clone()`, GPU allocation, reshaping, NumPy interop (Colab T4) | `10,000x10,000` matmul: **`18.2016s`** CPU vs. **`0.5174s`** T4 GPU (**`35.18x`** speedup) |
| `02` | [02_autograd.ipynb](fundamentals/02_autograd.ipynb) | Scalar tensors | Dynamic computation DAG, `.backward()`, chain rule vs. manual BCE derivatives, `.zero_()`, `detach()` / `no_grad()` | Executed (`k.grad = -5.4668`; manual `dw = 6.6918`, `db = 0.9988`) |
| `03` | [03_training_pipeline.ipynb](fundamentals/03_training_pipeline.ipynb) | Breast Cancer remote CSV (`569 x 33` -> 30 features) | Manual `MySimpleNN` class, `StandardScaler`, `LabelEncoder`, manual gradient step (`lr=0.1`, 25 epochs) | Executed; loss `4.1420 -> 0.9023`, un-tuned baseline **`63.60%`** test accuracy |
| `04` | [04_nn_module_and_linear_check.ipynb](fundamentals/04_nn_module_and_linear_check.ipynb) | Synthetic `[1.0, 2.0, 3.0]` and `rand(10, 5)` | Verifies `nn.Linear(3, 1)` against `weight @ x + bias`, `nn.Module` + `nn.Sequential(5->3->1)`, `named_parameters()`, `torchinfo` | Executed (`nn.Linear` output `tensor([1.5244])` matches manual math) |
| `05` | [05_dataset_and_dataloader.ipynb](fundamentals/05_dataset_and_dataloader.ipynb) | `make_classification` (`10` samples, 2 features) | Custom `Dataset` (`__len__`, `__getitem__`) and `DataLoader(batch_size=2, shuffle=False)` | Colab outputs saved (`len=10`, `5` batches) |
| `06` | [06_ann_fashion_mnist.ipynb](fundamentals/06_ann_fashion_mnist.ipynb) | `fmnist_small.csv` (`6,000 x 785`; tracked in [fundamentals/data/fmnist_small.csv](fundamentals/data/fmnist_small.csv)) | CPU `MyNN` (`784 -> 128 -> 64 -> 10`, `ReLU`), `CrossEntropyLoss`, `SGD(lr=0.1)`, `batch_size=32`, 100 epochs | Colab CPU outputs saved; loss `1.3216 -> 0.0083`, **`83.25%`** test accuracy |
| `07` | [07_ann_fashion_mnist_gpu.ipynb](fundamentals/07_ann_fashion_mnist_gpu.ipynb) | `/content/fashion-mnist_train.csv` (`60,000 x 785`, Colab) | Same `784 -> 128 -> 64 -> 10` MLP moved to `cuda` with `pin_memory=True` (`100` epochs) | Colab T4 GPU outputs saved; **`88.69%`** test / **`97.96%`** train accuracy |
| `08` | [08_ann_fashion_mnist_optimized.ipynb](fundamentals/08_ann_fashion_mnist_optimized.ipynb) | `/content/fashion-mnist_train.csv` (`60,000 x 785`, Colab) | Adds `BatchNorm1d`, `Dropout(0.3)`, and `weight_decay=1e-4` (`SGD(lr=0.1)`, `100` epochs, `cuda`) | Colab GPU outputs saved; **`88.33%`** test / **`93.25%`** train accuracy (reduced overfitting gap) |
| `09` | [09_optuna_hyperparameter_tuning.ipynb](fundamentals/09_optuna_hyperparameter_tuning.ipynb) | `/content/fashion-mnist_train.csv` (`60,000 x 785`, Colab) | Optuna (`10` trials) over hidden layers (`1–5`), width (`8–128`), dropout (`0.1–0.5`), batch size, epochs | Colab GPU outputs saved; best trial **`89.08%`** test accuracy (`4` layers, `88` units, `20` ep, `bs=128`) |
| `10` | [10_cnn_fashion_mnist.ipynb](fundamentals/10_cnn_fashion_mnist.ipynb) | `/content/fashion-mnist_train.csv` (`60,000 x 785`, Colab) | 2-block CNN (`1->32->64`, `Conv2d` + `BatchNorm2d` + `MaxPool2d(2)`) + `3136->128->64->10` classifier (`Dropout(0.4)`, 100 ep, `cuda`) | Colab GPU outputs saved; **`92.62%`** test / **`99.99%`** train accuracy |
| `11` | [11_transfer_learning_fashion_mnist.ipynb](fundamentals/11_transfer_learning_fashion_mnist.ipynb) | `/content/fmnist_small.csv` (`6,000 x 785`, Colab) | Pretrained `vgg16` (`features` frozen), `28x28` grayscale resized/cropped to `224x224` RGB, new `25088->1024->512->10` head, `Adam(lr=0.0001)` | Colab partial run saved (1 batch/`break` per epoch, 10 ep); evaluation cells unexecuted |
| `12` | [12_rnn_qa_system.ipynb](fundamentals/12_rnn_qa_system.ipynb) | `/content/100_Unique_QA_Dataset.csv` (`90` rows, `vocab=324`, Colab) | `SimpleRNN` (`Embedding(324, 50) -> RNN(50, 64) -> Linear(64, 324)`), `Adam(lr=0.001)`, 20 epochs (`batch_size=1`) | Colab outputs saved; loss `523.71 -> 11.59`, verified sample inference (`jupiter`) |
| `13` | [13_lstm_next_word_predictor.ipynb](fundamentals/13_lstm_next_word_predictor.ipynb) | Inline 78-line FAQ text (`vocab=289`, `942` sequences) | `LSTMModel` (`Embedding(289, 100) -> LSTM(100, 150) -> Linear(150, 289)`), `nltk` word tokenization, `Adam(lr=0.001)`, 50 epochs | Colab outputs saved; loss `166.54 -> 4.38`, **`95.65%`** training sequence accuracy + 10-word rollout |

Tracked fundamentals dataset: [fundamentals/data/fmnist_small.csv](fundamentals/data/fmnist_small.csv) (`12.70 MB`, `6,000` Fashion-MNIST rows x `785` columns).

## Projects (`projects/`)

| Project | Notebook | Dataset | Architecture & Setup | Verified Outcome |
| :--- | :--- | :--- | :--- | :--- |
| DateFruit Classification | [projects/ann_datefruit_classification/ann_classification.ipynb](projects/ann_datefruit_classification/ann_classification.ipynb) | [data/datefruit_dataset.csv](projects/ann_datefruit_classification/data/datefruit_dataset.csv) | 3-layer MLP (`X.shape[1] -> 64 -> 64 -> 7`, `ReLU`, `CrossEntropyLoss`, `Adam`, 100 epochs) | **`93.89%`** test accuracy (`93.8889%`) |
| Combined Cycle Power Plant Regression | [projects/ann_powerplant_regression/ann_regression.ipynb](projects/ann_powerplant_regression/ann_regression.ipynb) | [data/powerplant_data.csv](projects/ann_powerplant_regression/data/powerplant_data.csv) (`9,568 x 5`) | Regression MLP saving best validation weights to `best_model.pt` | Test MSE **`17.82`** (`17.8177`), `R^2` **`0.9377`** |
| CIFAR-10 Classification | [projects/cnn_cifar10/cnn_cifar10.ipynb](projects/cnn_cifar10/cnn_cifar10.ipynb) | `CIFAR10(root="./data", download=True)` | 3-conv-block CNN (`3 -> 32 -> 64 -> 128`, `MaxPool2d(2,2)`, `2048 -> 256 -> 10` FC, 10 epochs, `Adam`) | **`74.71%`** test accuracy |
| Cats vs. Dogs Classification | [projects/cnn_cats_vs_dogs/cnn_cats_vs_dogs.ipynb](projects/cnn_cats_vs_dogs/cnn_cats_vs_dogs.ipynb) | Kaggle Dogs vs. Cats (`25,002` images: `20,001` train / `5,001` val) | 6-conv CNN (`32/32 -> 64/64 -> 128/128`, `BatchNorm2d`, `Dropout(0.5)`, `ReduceLROnPlateau`, `17,066,210` params, trained on Kaggle T4) | **`90.26%`** best val accuracy (`0.90` Cat / `0.91` Dog F1) |

## Reproducibility Notes
- **Colab vs. Local Dataset Paths (`fundamentals/`):** Notebooks are preserved with their original Colab code and saved outputs:
  - `06_ann_fashion_mnist.ipynb` reads `'fmnist_small.csv'` and `11_transfer_learning_fashion_mnist.ipynb` reads `'/content/fmnist_small.csv'`; update the `pd.read_csv(...)` path to `'data/fmnist_small.csv'` when running locally from `fundamentals/`.
  - `07`–`10` reference Google Colab's full 60k Fashion-MNIST CSV (`'/content/fashion-mnist_train.csv'`), and `12_rnn_qa_system.ipynb` references `'/content/100_Unique_QA_Dataset.csv'`; neither external CSV is stored in the repository.
  - `03_training_pipeline.ipynb` loads the Breast Cancer CSV directly via HTTPS, `13_lstm_next_word_predictor.ipynb` embeds its corpus inline (`nltk` `punkt` / `punkt_tab`), `04` uses `torchinfo`, and `09` uses `optuna`.
- **CIFAR-10 Data:** Local downloaded batches under `projects/cnn_cifar10/data/` are gitignored and auto-download on first execution via `torchvision.datasets.CIFAR10(root="./data", download=True)`.
- **Cats vs. Dogs Dataset:** Notebook targets Kaggle's mounted path (`/kaggle/input/datasets/shaunthesheep/microsoft-catsvsdogs-dataset`); update `base_path` / `pet_path` if running locally.
- **Model Checkpoints:** Saved weight files (`best_model.pt`, `best_model.pth`) are excluded via root [.gitignore](../.gitignore).
