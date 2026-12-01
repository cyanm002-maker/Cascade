import numpy as np 

def encode_energy_gev(energies_raw:np.ndarray) -> np.ndarray:
    """Convert incident energies from Mev to Gev and apply log10 conditioning"""
    energies_gev = np.asarray(energies_raw,dtype=np.float32).reshape(-1) /1000.0
    return np.log10(np.clip(energies_gev,1e-10,None)).reshape(-1,1)


def preprocess_voxels(voxels_mev:np.ndarray,eps:float=1e-6) -> np.ndarray:
    """Map non-negative voxel energies (MeV) into log space"""
    clipped = np.clip(np.asarray(voxels_mev,dtype=np.float32),0.0,None)
    return np.log(clipped+eps)


def invert_voxels(
        pred_log:np.ndarray,
        eps:float = 1e-6,
        threshold_mev:float = 0.015,
        max_log:float = 20.0
) -> np.ndarray:
    """Invert log-space predictions back to Mev and apply readout zero-suppression"""
    safe_log = np.nan_to_num(pred_log,nan=50.0,posinf=max_log,neginf=50.0)
    clamped_log = np.clip(safe_log,-50.0,max_log)
    energy_mev = np.clip(np.exp(clamped_log) - eps,0.0,None)
    return np.where(energy_mev > threshold_mev,energy_mev,0.0)