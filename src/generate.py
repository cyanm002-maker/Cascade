import numpy as np
import torch

from src.transforms import encode_energy_gev, invert_voxels


@torch.no_grad()
def generate_showers(
    model: torch.nn.Module,
    ckpt_path: str,
    energies_raw: np.ndarray,
    model_type: str = "flow",
    steps: int = 30,
    batch_size: int = 128,
    shower_shape: tuple[int, ...] = (45, 16, 9),
    eps: float = 1e-6,
    threshold_mev: float = 0.015,
    device: str = "cuda",
) -> np.ndarray:
    """Generate physical MeV showers from a saved checkpoint."""
    ckpt = torch.load(ckpt_path, map_location=device)
    state_dict = ckpt.get("model_state_dict") or ckpt.get("model_state") or ckpt
    model.load_state_dict(state_dict)
    model.to(device)
    model.eval()

    cond_all = encode_energy_gev(energies_raw)
    generated = []
    dt = 1.0 / steps

    for start in range(0, len(cond_all), batch_size):
        c_batch = torch.tensor(cond_all[start : start + batch_size], dtype=torch.float32, device=device)
        b = c_batch.size(0)

        if model_type == "cvae":
            pred_log = model.sample(c_batch, shower_shape=shower_shape, device=device)
        else:
            x = torch.randn(b, *shower_shape, device=device)
            for step in range(steps, 0, -1):
                tau = torch.full((b, 1), step / steps, device=device)
                v = model(x, tau, c_batch)
                x = x - dt * v
            pred_log = x

        pred_mev = invert_voxels(
            pred_log.cpu().numpy(),
            eps=eps,
            threshold_mev=threshold_mev,
        )
        generated.append(pred_mev)

    return np.concatenate(generated, axis=0)