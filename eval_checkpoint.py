import time
import h5py
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn


class ConditionalFlowMLP(nn.Module):
    """Velocity network v_theta(x_tau, tau, cond) for flow matching."""

    def __init__(self, voxel_dim: int = 368, cond_dim: int = 1, hidden_dim: int = 512):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(voxel_dim + 1 + cond_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, voxel_dim),
        )

    def forward(self, x_tau: torch.Tensor, tau: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        b = x_tau.size(0)
        inp = torch.cat([x_tau.view(b, -1), tau.view(b, 1), cond.view(b, -1)], dim=-1)
        return self.net(inp).view_as(x_tau)


def encode_energy(energies_raw: np.ndarray) -> np.ndarray:
    """Convert energies (MeV -> GeV) and apply log10 conditioning."""
    energies_gev = np.asarray(energies_raw, dtype=np.float32).reshape(-1) / 1000.0
    return np.log10(np.clip(energies_gev, 1e-10, None)).reshape(-1, 1)


def invert_voxels(
    pred_log: np.ndarray,
    eps: float = 1e-6,
    threshold_mev: float = 1.0,
    max_log: float = 20.0,
) -> np.ndarray:
    """Map log-space predictions back to physical MeV and apply zero-suppression."""
    safe_log = np.nan_to_num(pred_log, nan=-50.0, posinf=max_log, neginf=-50.0)
    clamped = np.clip(safe_log, -50.0, max_log)
    energy_mev = np.clip(np.exp(clamped) - eps, 0.0, None)
    return np.where(energy_mev > threshold_mev, energy_mev, 0.0)


@torch.no_grad()
def sample_showers(
    model: nn.Module,
    energies_raw: np.ndarray,
    voxel_dim: int,
    steps: int = 30,
    batch_size: int = 128,
    threshold_mev: float = 1.0,
    device: str = "cpu",
) -> np.ndarray:
    """Generate showers via backward Euler integration from tau=1 to tau=0."""
    model.eval()
    cond_all = encode_energy(energies_raw)
    dt = 1.0 / steps
    outputs = []

    for start in range(0, len(cond_all), batch_size):
        c_batch = torch.tensor(cond_all[start : start + batch_size], dtype=torch.float32, device=device)
        b = c_batch.size(0)
        x = torch.randn(b, voxel_dim, device=device)

        for step in range(steps, 0, -1):
            tau = torch.full((b, 1), step / steps, device=device)
            v = model(x, tau, c_batch)
            x = x - dt * v

        outputs.append(invert_voxels(x.cpu().numpy(), threshold_mev=threshold_mev))

    return np.concatenate(outputs, axis=0)


def inspect_hdf5_keys(hdf5_path: str):
    """Print available keys and shapes inside an HDF5 file."""
    with h5py.File(hdf5_path, "r") as f:
        print("HDF5 keys:", list(f.keys()))
        for k in f.keys():
            print(f"  {k}: shape={f[k].shape}, dtype={f[k].dtype}")


def evaluate_checkpoint(
    ckpt_path: str,
    ref_hdf5_path: str,
    shower_key: str = "showers",
    energy_key: str = "incident_energies",
    voxel_dim: int = 368,
    hidden_dim: int = 512,
    threshold_mev: float = 1.0,
    n_events: int = 500,
    batch_size: int = 128,
    steps: int = 30,
    save_plot_path: str | None = "eval_summary.png",
):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("Using device:", device)

    # Load reference slice
    with h5py.File(ref_hdf5_path, "r") as f:
        total = f[energy_key].shape[0]
        n = min(n_events, total)
        ref_energies = f[energy_key][:n].astype(np.float32).squeeze()
        ref_raw = f[shower_key][:n].astype(np.float32).reshape(n, voxel_dim)

    ref_clipped = np.clip(ref_raw, 0.0, None)
    ref_mev = np.where(ref_clipped > threshold_mev, ref_clipped, 0.0)

    # Load trained checkpoint weights
    model = ConditionalFlowMLP(voxel_dim=voxel_dim, cond_dim=1, hidden_dim=hidden_dim).to(device)
    ckpt = torch.load(ckpt_path, map_location=device)
    state_dict = ckpt.get("model_state_dict") or ckpt.get("model_state") or ckpt
    model.load_state_dict(state_dict)

    # Generate showers and time inference
    if device == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()

    gen_mev = sample_showers(
        model=model,
        energies_raw=ref_energies,
        voxel_dim=voxel_dim,
        steps=steps,
        batch_size=batch_size,
        threshold_mev=threshold_mev,
        device=device,
    )

    if device == "cuda":
        torch.cuda.synchronize()
    elapsed = time.perf_counter() - t0

    # Basic evaluation metrics
    energies_mev = np.clip(ref_energies.astype(np.float64), 1e-8, None)
    gen_total_e = gen_mev.sum(axis=1, dtype=np.float64)
    ref_total_e = ref_mev.sum(axis=1, dtype=np.float64)

    gen_ratio = float(np.mean(gen_total_e / energies_mev))
    ref_ratio = float(np.mean(ref_total_e / energies_mev))
    gen_sparsity = float(np.mean(gen_mev == 0.0))
    ref_sparsity = float(np.mean(ref_mev == 0.0))
    ms_per_shower = (elapsed / n) * 1000.0

    print(f"Events evaluated   : {n}")
    print(f"Generation speed   : {ms_per_shower:.3f} ms/shower ({elapsed:.2f}s total, batch_size={batch_size})")
    print(f"Mean Energy Ratio  : Gen={gen_ratio:.4f} | Ref={ref_ratio:.4f}")
    print(f"Mean Sparsity      : Gen={gen_sparsity:.4f} | Ref={ref_sparsity:.4f}")
    print(f"Mean Total Energy  : Gen={gen_total_e.mean():.2f} MeV | Ref={ref_total_e.mean():.2f} MeV")

    # Simple 2-panel comparison plot
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    axes[0].hist(np.log10(np.clip(gen_total_e, 1e-3, None)), bins=30, alpha=0.6, label="Generated", density=True)
    axes[0].hist(np.log10(np.clip(ref_total_e, 1e-3, None)), bins=30, alpha=0.6, label="Reference", density=True)
    axes[0].set_title("log10(Total Shower Energy [MeV])")
    axes[0].set_xlabel("log10(Energy [MeV])")
    axes[0].legend()

    gen_event_sparsity = np.mean(gen_mev == 0.0, axis=1)
    ref_event_sparsity = np.mean(ref_mev == 0.0, axis=1)
    axes[1].hist(gen_event_sparsity, bins=30, alpha=0.6, label="Generated", density=True)
    axes[1].hist(ref_event_sparsity, bins=30, alpha=0.6, label="Reference", density=True)
    axes[1].set_title("Per-Shower Voxel Sparsity")
    axes[1].set_xlabel("Zero Fraction")
    axes[1].legend()

    plt.tight_layout()
    if save_plot_path:
        plt.savefig(save_plot_path, dpi=150)
        print("Saved plot to:", save_plot_path)
    plt.show()


if __name__ == "__main__":
    # Update these paths to match your local PC files
    CKPT_FILE = "flow-model5.pt"
    REF_HDF5 = "dataset_1_photons_2.hdf5"  # or dataset_1_photons_1.hdf5

    # Uncomment the line below first if you need to check exact HDF5 key names:
    # inspect_hdf5_keys(REF_HDF5)

    evaluate_checkpoint(
        ckpt_path=CKPT_FILE,
        ref_hdf5_path=REF_HDF5,
        shower_key="showers",
        energy_key="incident_energies",
        voxel_dim=368,        # 368 for Dataset 1 photons; 533 for pions; 6480 for Dataset 2
        hidden_dim=512,
        threshold_mev=1.0,    # 1.0 MeV for Dataset 1; 0.015 MeV for Dataset 2
        n_events=500,
        batch_size=128,
        steps=30,
        save_plot_path="eval_summary.png",
    )