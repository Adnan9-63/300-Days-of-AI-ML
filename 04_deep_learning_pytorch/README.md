# Deep Learning with PyTorch (`04_deep_learning_pytorch`)

PyTorch fundamentals and neural network projects spanning tabular MLPs and Convolutional Neural Networks (CNNs) for image classification. All notebooks in this module are implemented strictly in **PyTorch** (`torch`, `torch.nn`, `torch.optim`, `torchvision`).

## Fundamentals (`fundamentals/`)

| Notebook | Status | Scope & Notes |
| :--- | :--- | :--- |
| [fundamentals/01_tensors_and_gpu_benchmark.ipynb](fundamentals/01_tensors_and_gpu_benchmark.ipynb) | Complete (`69` executed cells on Colab T4) | Tensor creation (`empty`, `zeros`, `ones`, `rand`), in-place memory aliasing vs. `.clone()`, CUDA device transfers, reshaping (`reshape`, `flatten`, `permute`, `unsqueeze`, `squeeze`), NumPy interop (`numpy()`, `from_numpy()`), and a `10,000x10,000` matrix multiplication benchmark: **`18.2016s` CPU vs. `0.5174s` T4 GPU (`35.18x` speedup)**. |
| [fundamentals/04_neuron_linear_check.ipynb](fundamentals/04_neuron_linear_check.ipynb) | Complete | Uses `torch.nn.Linear(in_features=3, out_features=1)` (`torch.manual_seed(42)`) on `tensor([1.0, 2.0, 3.0])` and verifies `neuron(inputs)` (`tensor([1.5244])`) against manual `neuron.weight @ inputs + neuron.bias`. |

*Note: Additional PyTorch fundamentals notebooks (autograd mechanics and end-to-end `nn.Module` training pipelines) are planned between `01` and `04`.*

## Projects (`projects/`)

| Project | Notebook | Dataset | Architecture & Setup | Verified Outcome |
| :--- | :--- | :--- | :--- | :--- |
| DateFruit Classification | [projects/ann_datefruit_classification/ann_classification.ipynb](projects/ann_datefruit_classification/ann_classification.ipynb) | [data/datefruit_dataset.csv](projects/ann_datefruit_classification/data/datefruit_dataset.csv) | 3-layer MLP (`X.shape[1] -> 64 -> 64 -> 7`, `ReLU`, `CrossEntropyLoss`, `Adam`, 100 epochs) | **`93.89%`** test accuracy (`93.8889%`) |
| Combined Cycle Power Plant Regression | [projects/ann_powerplant_regression/ann_regression.ipynb](projects/ann_powerplant_regression/ann_regression.ipynb) | [data/powerplant_data.csv](projects/ann_powerplant_regression/data/powerplant_data.csv) (`9,568 x 5`) | Regression MLP saving best validation weights to `best_model.pt` | Test MSE **`17.82`** (`17.8177`), `R^2` **`0.9377`** |
| CIFAR-10 Classification | [projects/cnn_cifar10/cnn_cifar10.ipynb](projects/cnn_cifar10/cnn_cifar10.ipynb) | `CIFAR10(root="./data", download=True)` | 3-conv-block CNN (`3 -> 32 -> 64 -> 128`, `MaxPool2d(2,2)`, `2048 -> 256 -> 10` FC, 10 epochs, `Adam`) | **`74.71%`** test accuracy |
| Cats vs. Dogs Classification | [projects/cnn_cats_vs_dogs/cnn_cats_vs_dogs.ipynb](projects/cnn_cats_vs_dogs/cnn_cats_vs_dogs.ipynb) | Kaggle Dogs vs. Cats (`25,002` images: `20,001` train / `5,001` val) | 6-conv CNN (`32/32 -> 64/64 -> 128/128`, `BatchNorm2d`, `Dropout(0.5)`, `ReduceLROnPlateau`, `17,066,210` params, trained on Kaggle T4) | **`90.26%`** best val accuracy (`0.90` Cat / `0.91` Dog F1) |

## Reproducibility Notes
- **CIFAR-10 Data:** Local downloaded batches under `projects/cnn_cifar10/data/` are gitignored and auto-download on first execution via `torchvision.datasets.CIFAR10(root="./data", download=True)`.
- **Cats vs. Dogs Dataset:** Notebook targets Kaggle's mounted path (`/kaggle/input/datasets/shaunthesheep/microsoft-catsvsdogs-dataset`); update `base_path` / `pet_path` if running locally.
- **Model Checkpoints:** Saved weight files (`best_model.pt`, `best_model.pth`) are excluded via root [.gitignore](../.gitignore).
