# ShowerForge `src/` Package Guide

This document explains what each file inside the `src/` folder does and how data flows through the codebase from raw `.hdf5` datasets to trained `.pt` checkpoints and physics evaluation plots.

---

## Folder Overview

```text
src/
├── __init__.py      # Marks src/ as a Python package
├── transforms.py    # Converts energies/voxels to log space and back to MeV
├── dataset.py       # Reads slices from HDF5 files for PyTorch training
├── models.py        # Defines ConditionalVAE and ConditionalFlowMLP models
├── train.py         # Trains a model and saves .pt checkpoints per epoch
├── generate.py      # Loads a .pt checkpoint and generates synthetic showers
└── evaluate.py      # Compares generated showers against reference physics data
```

---

## End-to-End Data Flow

```text
[HDF5 Dataset]
   │  (incident_energies in MeV, showers in MeV)
   ▼
src/dataset.py + src/transforms.py
   │  • Converts MeV -> GeV and applies log10 conditioning
   │  • Squishes voxel energies into natural log space: ln(max(x, 0) + eps)
   ▼
src/models.py + src/train.py
   │  • Trains ConditionalVAE or ConditionalFlowMLP on batches
   │  • Saves learned weights to outputs/checkpoints/*.pt
   ▼
src/generate.py + src/transforms.py
   │  • Loads .pt weights in eval() mode
   │  • Samples showers in log space
   │  • Clamps & exponentiates back to MeV, applying readout cutoff
   ▼
src/evaluate.py
      • Computes Energy Ratio, Sparsity, and Longitudinal/Radial/Angular MAEs
      • Saves comparison plots to outputs/figures/
```

---

## File-by-File Breakdown

### 1. `src/__init__.py`
* **Purpose:** Tells Python that `src/` is an importable package.
* **Why it matters:** Allows you to run commands cleanly from the repository root such as `python -m src.train` or `python -m src.evaluate` without import path errors.

---

### 2. `src/transforms.py`
* **Purpose:** Handles numerical scaling before training and physical unit recovery after generation.
* **Key Functions:**
  * `encode_energy_gev(energies_raw)`: Converts incoming particle energy from $\text{MeV}$ to $\text{GeV}$ (`/ 1000.0`) and applies $\log_{10}$ so wide energy ranges ($1\text{ GeV}$ to $1\text{ TeV}$) map onto a compact $0$ to $3$ conditioning scale.
  * `preprocess_voxels(voxels_mev, eps=1e-6)`: Clips negative numbers to $0.0$, adds a tiny offset $\epsilon = 10^{-6}$ so $\ln(0)$ never occurs, and takes the natural logarithm $\ln(x + \epsilon)$.
  * `invert_voxels(pred_log, eps=1e-6, threshold_mev=0.015, max_log=20.0)`:
    1. Sanitizes `NaN`/`inf` and clamps log-space predictions to `[-50.0, 20.0]` so `np.exp(...)` never overflows `float32`.
    2. Reverses the log transform via $\max(\exp(y) - \epsilon, 0)$.
    3. Applies the detector zero-suppression readout threshold (`0.015 MeV` for Dataset 2; `1.0 MeV` for Dataset 1), setting smaller noise values to `0.0`.

---

### 3. `src/dataset.py`
* **Purpose:** Streams shower events from `.hdf5` files into PyTorch without unpacking files onto disk or exhausting RAM.
* **How `ShowerForgeDataset` works:**
  * `__init__`: Opens the `.hdf5` file in read-only mode (`"r"`), counts available events (capped by `max_events` if set), and pre-encodes all incident energies into log-conditioned values.
  * `__len__`: Returns the total number of events in the dataset slice.
  * `__getitem__(idx)`: Fetches shower `#idx` from disk, reshapes it to `(45, 16, 9)` (or keeps it flat if `reshape_grid=None`), transforms voxel energies into log space using `preprocess_voxels`, and returns `(log_voxel_tensor, cond_tensor)`.

---

### 4. `src/models.py`
* **Purpose:** Defines the neural network architectures and their training loss functions.
* **Components:**
  * **`ConditionalVAE` & `cvae_loss` (Stage 1 Baseline):**
    * `encode(x, c)`: Flattens the shower, joins it with the energy condition $c$, and predicts latent mean $\boldsymbol{\mu}$ and clamped log-variance $\log \boldsymbol{\sigma}^2$.
    * `reparameterize(mu, logvar)`: Samples latent vector $\mathbf{z} = \boldsymbol{\mu} + \boldsymbol{\sigma} \odot \boldsymbol{\epsilon}$ so gradients can flow through random sampling.
    * `decode(z, c, out_shape)`: Reconstructs predicted log-voxel values from $(\mathbf{z}, c)$.
    * `sample(cond, ...)`: Draws fresh standard normal noise $\mathbf{z} \sim \mathcal{N}(\mathbf{0}, \mathbf{I})$ to generate new showers at inference time.
    * `cvae_loss`: Combines MSE reconstruction error with scaled KL divergence ($\beta \cdot D_{\text{KL}}$).
  * **`ConditionalFlowMLP` & `flow_matching_loss` (Stage 2 Model):**
    * `forward(x_tau, tau, cond)`: Takes a partially noisy shower $\mathbf{x}_\tau$, flow time $\tau \in [0, 1]$, and energy condition $c$, and predicts the velocity field $v_\theta(\mathbf{x}_\tau, \tau, c)$.
    * `flow_matching_loss`: Blends real log-showers $\mathbf{x}_0$ with Gaussian noise $\boldsymbol{\epsilon}$ along a straight line $\mathbf{x}_\tau = (1 - \tau)\mathbf{x}_0 + \tau\boldsymbol{\epsilon}$ and minimizes the MSE between predicted velocity and target velocity $\boldsymbol{\epsilon} - \mathbf{x}_0$.

---

### 5. `src/train.py`
* **Purpose:** Command-line training script that connects `ShowerForgeDataset`, `DataLoader`, and `models.py`, and saves `.pt` checkpoints.
* **Step-by-Step Working:**
  1. Parses CLI flags (`--model`, `--hdf5_path`, `--max_events`, `--batch_size`, `--epochs`, `--lr`, `--ckpt_dir`).
  2. Initializes `ShowerForgeDataset` and wraps it in a shuffled PyTorch `DataLoader`.
  3. Instantiates either `ConditionalVAE` or `ConditionalFlowMLP` on GPU (`cuda`) if available.
  4. Loops through epochs and mini-batches, computes loss, checks for `NaN`, clips gradient norms (`max_norm=1.0`), and updates weights with `AdamW`.
  5. Saves a `.pt` checkpoint dictionary (`epoch`, `model_type`, `model_state_dict`, `optimizer_state_dict`, `loss`) after every epoch.

---

### 6. `src/generate.py`
* **Purpose:** Runs inference using an already-trained `.pt` file—no retraining required.
* **How `generate_showers` works:**
  1. Loads `model_state_dict` from `ckpt_path` and switches the network to `model.eval()` inside `@torch.no_grad()`.
  2. Encodes target incident energies via `encode_energy_gev`.
  3. For `cvae`, calls `model.sample(...)`; for `flow`, starts from pure Gaussian noise at $\tau = 1$ and takes backward Euler steps ($\mathbf{x} \leftarrow \mathbf{x} - \Delta t \cdot v_\theta(\mathbf{x}, \tau, c)$) down to $\tau = 0$.
  4. Passes predicted log-voxels through `invert_voxels` to return physical $\text{MeV}$ showers.

---

### 7. `src/evaluate.py`
* **Purpose:** Measures physics accuracy and inference speed by comparing generated showers against held-out reference data.
* **What it computes & outputs:**
  * **Generation Speed:** Wall-clock latency in `ms/shower` for the chosen batch size.
  * **Mean Energy Ratio ($E_{\text{gen}} / E_{\text{inc}}$):** Checks whether total generated energy scales realistically with incoming particle energy.
  * **Mean Sparsity:** Fraction of voxels equal to `0.0 MeV` after applying the readout cutoff.
  * **Spatial Profile MAEs:** Mean Absolute Error between generated and reference average energy curves across the **45 longitudinal layers**, **9 radial bins**, and **16 angular bins**.
  * **Validation Figure:** Saves a 3-panel comparison plot (`longitudinal_profile`, `radial_profile`, and `sparsity` histogram) to `outputs/figures/`.

---

## Common Commands

### Train Flow-Matching Model
```bash
python -m src.train \
  --model flow \
  --hdf5_path data/dataset_2_1.hdf5 \
  --max_events 10000 \
  --epochs 15 \
  --batch_size 128 \
  --ckpt_dir outputs/checkpoints
```

### Evaluate Saved `.pt` Checkpoint
```bash
python -m src.evaluate \
  --model flow \
  --ckpt_path outputs/checkpoints/flow_mlp_ep15.pt \
  --ref_path data/dataset_2_1.hdf5 \
  --start_idx 80000 \
  --n_events 2000 \
  --out_dir outputs/figures
```