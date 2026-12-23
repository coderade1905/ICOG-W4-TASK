# Handwritten Digit Autoencoder: How Small Can the Representation Be?

## Overview

This project implements and evaluates a fully connected autoencoder for handwritten digit images using PyTorch.

The objective is to investigate how the size of the latent representation affects the model's ability to reconstruct handwritten digits.

Three autoencoders are trained and compared using bottleneck dimensions of **2, 8, and 16**, under the same experimental conditions.

The models learn without digit labels by attempting to reconstruct their input images.

## Dataset

The experiment uses `digits_autoencoder.csv`, containing 1,797 handwritten digit images.

Each image is represented by 64 pixel values corresponding to an 8 × 8 grayscale image.

| Split | Images | Purpose |
|---|---:|---|
| Training | 1,257 | Update model weights |
| Validation | 270 | Monitor training and select checkpoints |
| Test | 270 | Evaluate final reconstruction quality |

**Preprocessing:**
- Verify dataset size, split counts, and pixel range.
- Extract the 64 pixel columns (`pixel_00` to `pixel_63`).
- Convert pixel values to floating point.
- Normalize pixel values from 0–16 to 0–1 by dividing by 16.
- Preserve sample IDs for reconstruction comparisons.

Sample normalized training images:

![Original Training Samples](figures/original_training_samples.png)

## Model Architecture

The autoencoder consists of an encoder and a decoder.

**Encoder:**
- Input layer: 64 neurons.
- Hidden layer: 32 neurons with ReLU activation.
- Bottleneck: 2, 8, or 16 neurons with ReLU activation.

**Decoder:**
- Hidden layer: 32 neurons with ReLU activation.
- Output layer: 64 neurons with Sigmoid activation.

The output is a reconstructed 64-pixel image.

Mean Squared Error (MSE) is used as the reconstruction loss, and Adam is used as the optimizer.

## Experimental Configuration

All three models use the same experimental setup.

| Setting | Value |
|---|---|
| Bottleneck dimensions | 2, 8, 16 |
| Hidden layer size | 32 |
| Optimizer | Adam |
| Learning rate | 0.01 |
| Loss function | Mean Squared Error |
| Epochs | 30 |
| Batch size | 64 |
| Random seed | 42 |
| Device | CPU |
| Checkpoint selection | Lowest validation MSE |

The learning rate was selected through preliminary experiments using the 8-dimensional model (see [`figures/learning_rate_selection.png`](figures/learning_rate_selection.png)).

![Learning Rate Selection](figures/learning_rate_selection.png)

Each final model is trained from scratch. The checkpoint with the lowest validation loss is restored before test evaluation. In case of ties, the earliest epoch is selected.

## Results

The final test reconstruction errors are:

| Bottleneck | Parameters | Best Epoch | Validation MSE | Test MSE |
|---|---:|---:|---:|---:|
| 2 | 4,354 | 30 | 0.042719 | 0.040557 |
| 8 | 4,744 | 30 | 0.025943 | 0.024302 |
| 16 | 5,264 | 30 | 0.020457 | 0.018766 |

The 16-dimensional bottleneck achieved the lowest test reconstruction error.

Increasing the bottleneck dimension from 2 to 16 reduced test MSE by approximately 53.73%.

### Saved Figures

**Training and Validation Curves**

![Training and Validation Loss](figures/training_validation_curves.png)

**Test MSE by Bottleneck Dimension**

![Test Reconstruction Error (Bar)](figures/test_mse_by_dimension_bar.png)

![Representation Size vs Reconstruction Error](figures/test_mse_by_dimension_line.png)

**Fixed Reference Reconstructions (IDs 5 and 13)**

![Fixed Reference Images: Original vs Reconstructed](figures/reference_reconstructions.png)

**Failure Comparison (Hardest `d = 2` Test IDs 1572 and 1508)**

![Comparison of the Two Hardest Images for Bottleneck 2](figures/failure_reconstructions.png)

## Project Structure

```text
autoencoder-assignment/
│
├── AutoEncoder.ipynb
├── digits_autoencoder.csv
├── requirements.txt
├── README.md
│
├── training_history.csv
├── final_bottleneck_comparison.csv
├── failure_comparison.csv
│
├── autoencoder_latent_2.pth
├── autoencoder_latent_8.pth
├── autoencoder_latent_16.pth
│
└── figures/
    ├── original_training_samples.png
    ├── learning_rate_selection.png
    ├── training_validation_curves.png
    ├── test_mse_by_dimension_bar.png
    ├── test_mse_by_dimension_line.png
    ├── reference_reconstructions.png
    └── failure_reconstructions.png
```

The CSV files, model checkpoints, and saved figures in `figures/` are generated when the notebook is executed.

## Requirements

- Python `3.12.3`
- `numpy==2.5.5`
- `pandas==3.1.2`
- `matplotlib==3.11.2`
- `torch==2.14.1` (executed with `2.14.1+cu130` on `DEVICE = torch.device("cpu")`)
- `notebook==7.7.0`

## Installation

Optionally create and activate a virtual environment:

```bash
python3 -m venv .venv
source .venv/bin/activate
```

Install the required Python packages:

```bash
pip install -r requirements.txt
```

## How to Run

1. Clone or download the project.
2. Place `digits_autoencoder.csv` in the project root directory alongside `AutoEncoder.ipynb`.
3. Install the required dependencies with `pip install -r requirements.txt`.
4. Open the notebook:

```bash
jupyter notebook AutoEncoder.ipynb
```

5. Execute the notebook cells sequentially (all three final runs use random seed `42`).

The notebook performs dataset verification, preprocessing, learning-rate selection, model training, validation, test evaluation, visualization, and output saving.

## Generated Outputs

The notebook generates the following results:

| Output | Description |
|---|---|
| `training_history.csv` | Training and validation MSE for every epoch and bottleneck dimension |
| `final_bottleneck_comparison.csv` | Final validation and test performance |
| `failure_comparison.csv` | Reconstruction errors for the two most difficult test images |
| `autoencoder_latent_2.pth` | Selected checkpoint for the 2-dimensional model |
| `autoencoder_latent_8.pth` | Selected checkpoint for the 8-dimensional model |
| `autoencoder_latent_16.pth` | Selected checkpoint for the 16-dimensional model |
| [`figures/original_training_samples.png`](figures/original_training_samples.png) | Sample grid of normalized original training digits |
| [`figures/learning_rate_selection.png`](figures/learning_rate_selection.png) | Validation MSE curve across candidate learning rates (`d=8`) |
| [`figures/training_validation_curves.png`](figures/training_validation_curves.png) | Per-epoch training and validation MSE curves for `d = 2, 8, 16` |
| [`figures/test_mse_by_dimension_bar.png`](figures/test_mse_by_dimension_bar.png) | Bar chart of held-out test MSE by bottleneck dimension |
| [`figures/test_mse_by_dimension_line.png`](figures/test_mse_by_dimension_line.png) | Line plot of bottleneck dimension vs. held-out test MSE |
| [`figures/reference_reconstructions.png`](figures/reference_reconstructions.png) | Original vs. reconstructed fixed reference test IDs (`5`, `13`) |
| [`figures/failure_reconstructions.png`](figures/failure_reconstructions.png) | Original vs. reconstructed hardest `d=2` test IDs (`1572`, `1508`) |

All plots are displayed inline in the notebook and automatically saved to `figures/` during execution.

## Conclusion

The experiment demonstrates that the size of the latent representation affects reconstruction quality.

The 2-dimensional representation provides the strongest compression but loses more information during reconstruction. The 8- and 16-dimensional representations preserve more image information, with the 16-dimensional model achieving the best reconstruction performance in this experiment.

However, reconstruction quality alone does not establish whether the learned representations are useful for classification, retrieval, or other downstream tasks. Such claims would require separate evaluation.

## Reproducibility

All three final experiments use random seed 42, identical preprocessing, the same architecture apart from bottleneck size, and the same training configuration.

The experiment uses fixed training, validation, and test partitions supplied with the dataset.

All models are trained from scratch and evaluated using the same held-out test images.