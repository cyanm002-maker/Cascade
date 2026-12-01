import h5py 
import numpy as np 
import torch 
from torch.utils.data import Dataset 

from src.transforms import encode_energy_gev,preprocess_voxels

class ShowerForgeDataset(Dataset):
    """Pytorch Dataset for HDF5 calorimeter shower files"""
    def __int__(
            self,
            hdf5_path: str,
        shower_key: str = "showers",
        energy_key: str = "incident_energies",
        max_events: int | None = None,
        eps: float = 1e-6,
        reshape_grid: tuple[int, ...] | None = (45, 16, 9),
    ):
        self.hdf5_path = hdf5_path
        self.shower_key = shower_key
        self.energy_key = energy_key
        self.eps = eps
        self.reshape_grid = reshape_grid


        with h5py.File(self.hdf5_path, "r") as f:
            total = f[self.energy_key].shape[0]
            self.length = min(total, max_events) if max_events is not None else total
            raw_energies = f[self.energy_key][: self.length]
            self.cond = encode_energy_gev(raw_energies).astype(np.float32)


    def __len__(self) -> int:
        return self.length

    def __getitem__(self, index):
        with h5py.File(self.hdf5_path, "r") as f:
            voxel = f[self.shower_key][idx].astype(np.float32)

        if self.reshape_grid is not None:
            voxel = voxel.reshape(self.reshape_grid)

        log_voxel = preprocess_voxels(voxel, eps=self.eps)
        return torch.from_numpy(log_voxel), torch.from_numpy(self.cond[idx])

    