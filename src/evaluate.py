import argparse
import os
import time
import h5py
import matplotlib.pyplot as plt
import numpy as np
import torch

from src.generate import generate_showers
from src.models import ConditionalFlowMLP, ConditionalVAE


def compute_physics_observables(showers_mev: np.ndarray, energies_raw: np.ndarray) -> dict:
    showers_4d = showers_mev.reshape(-1, 45, 16, 9)
    energies_mev = np.clip(np.asarray(energies_raw, dtype=np.float64).reshape(-1), 1e-8, None)
    total_energy = showers_4d.sum(axis=(1, 2, 3), dtype=np.float64)

    return {
        "total_energy": total_energy,
        "energy_ratio": total_energy / energies_mev,
        "longitudinal_profile": showers_4d.sum(axis=(2, 3), dtype=np.float64).mean(axis=0),
        "angular_profile": showers_4d.sum(axis=(1, 3), dtype=np.float64).mean(axis=0),
        "radial_profile": showers_4d.sum(axis=(1, 2), dtype=np.float64).mean(axis=0),
        "sparsity": np.mean(showers_4d == 0.0, axis=(1, 2, 3)),
    }


def parse_args():
    parser = argparse.ArgumentParser(description="Evaluate ShowerForge checkpoint against reference data")
    parser.add_argument("--model", type=str, choices=["cvae", "flow"], default="flow")
    parser.add_argument("--ckpt_path", type=str, required=True)
    parser.add_argument("--ref_path", type=str, default="/content/dataset_2_1.hdf5")
    parser.add_argument("--shower_key", type=str, default="showers")
    parser.add_argument("--energy_key", type=str, default="incident_energies")
    parser.add_argument("--start_idx", type=int, default=80000)
    parser.add_argument("--n_events", type=int, default=2000)
    parser.add_argument("--batch_size", type=int, default=128)
    parser.add_argument("--steps", type=int, default=30)
    parser.add_argument("--threshold_mev", type=float, default=0.015)
    parser.add_argument("--out_dir", type=str, default="/content/drive/MyDrive/ShowerForge/outputs/figures")
    return parser.parse_args()


def main():
    args = parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    os.makedirs(args.out_dir, exist_ok=True)

    with h5py.File(args.ref_path, "r") as f:
        total = f[args.energy_key].shape[0]
        end_idx = min(args.start_idx + args.n_events, total)
        ref_energies_raw = f[args.energy_key][args.start_idx:end_idx].astype(np.float32).squeeze()
        ref_raw = f[args.shower_key][args.start_idx:end_idx].astype(np.float32).reshape(-1, 45, 16, 9)

    ref_clipped = np.clip(ref_raw, 0.0, None)
    ref_showers_mev = np.where(ref_clipped > args.threshold_mev, ref_clipped, 0.0)

    model = (
        ConditionalVAE(input_dim=6480, cond_dim=1)
        if args.model == "cvae"
        else ConditionalFlowMLP(voxel_dim=6480, cond_dim=1)
    ).to(device)

    if device == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()

    gen_showers_mev = generate_showers(
        model=model,
        ckpt_path=args.ckpt_path,
        energies_raw=ref_energies_raw,
        model_type=args.model,
        steps=args.steps,
        batch_size=args.batch_size,
        threshold_mev=args.threshold_mev,
        device=device,
    )

    if device == "cuda":
        torch.cuda.synchronize()
    elapsed = time.perf_counter() - t0
    ms_per_shower = (elapsed / len(ref_energies_raw)) * 1000.0

    gen_obs = compute_physics_observables(gen_showers_mev, ref_energies_raw)
    ref_obs = compute_physics_observables(ref_showers_mev, ref_energies_raw)

    long_mae = float(np.mean(np.abs(gen_obs["longitudinal_profile"] - ref_obs["longitudinal_profile"])))
    rad_mae = float(np.mean(np.abs(gen_obs["radial_profile"] - ref_obs["radial_profile"])))
    ang_mae = float(np.mean(np.abs(gen_obs["angular_profile"] - ref_obs["angular_profile"])))

    print(f"Speed            : {ms_per_shower:.3f} ms/shower ({elapsed:.2f}s for {len(ref_energies_raw)} showers)")
    print(f"Mean Energy Ratio: Gen={gen_obs['energy_ratio'].mean():.4f} | Ref={ref_obs['energy_ratio'].mean():.4f}")
    print(f"Mean Sparsity    : Gen={gen_obs['sparsity'].mean():.4f} | Ref={ref_obs['sparsity'].mean():.4f}")
    print(f"Longitudinal MAE : {long_mae:.2f} MeV")
    print(f"Radial MAE       : {rad_mae:.2f} MeV")
    print(f"Angular MAE      : {ang_mae:.2f} MeV")

    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    axes[0].plot(gen_obs["longitudinal_profile"], label="Generated")
    axes[0].plot(ref_obs["longitudinal_profile"], label="Reference", linestyle="--")
    axes[0].set_title("Longitudinal Profile (45 Layers)")
    axes[0].set_xlabel("Layer Index")
    axes[0].set_ylabel("Mean Energy (MeV)")
    axes[0].legend()

    axes[1].plot(gen_obs["radial_profile"], label="Generated")
    axes[1].plot(ref_obs["radial_profile"], label="Reference", linestyle="--")
    axes[1].set_title("Radial Profile (9 Bins)")
    axes[1].set_xlabel("Radial Bin")
    axes[1].legend()

    axes[2].hist(gen_obs["sparsity"], bins=30, alpha=0.6, label="Generated", density=True)
    axes[2].hist(ref_obs["sparsity"], bins=30, alpha=0.6, label="Reference", density=True)
    axes[2].set_title("Voxel Sparsity")
    axes[2].set_xlabel("Zero Fraction")
    axes[2].legend()

    plt.tight_layout()
    fig_path = os.path.join(args.out_dir, f"{args.model}_evaluation.png")
    plt.savefig(fig_path, dpi=150)
    plt.close(fig)
    print("Saved figure to:", fig_path)


if __name__ == "__main__":
    main()