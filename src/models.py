import torch
import torch.nn as nn
import torch.nn.functional as F


class ConditionalVAE(nn.Module):
    """Baseline Conditional Variational Autoencoder."""

    def __init__(
        self,
        input_dim: int = 6480,
        cond_dim: int = 1,
        latent_dim: int = 64,
        hidden_dim: int = 512,
    ):
        super().__init__()
        self.input_dim = input_dim
        self.cond_dim = cond_dim
        self.latent_dim = latent_dim

        self.enc = nn.Sequential(
            nn.Linear(input_dim + cond_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
        )
        self.fc_mu = nn.Linear(hidden_dim, latent_dim)
        self.fc_logvar = nn.Linear(hidden_dim, latent_dim)

        self.dec = nn.Sequential(
            nn.Linear(latent_dim + cond_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, input_dim),
        )

    def encode(self, x: torch.Tensor, c: torch.Tensor):
        x_flat = x.view(x.size(0), -1)
        h = self.enc(torch.cat([x_flat, c.view(x.size(0), -1)], dim=-1))
        logvar = torch.clamp(self.fc_logvar(h), min=-10.0, max=10.0)
        return self.fc_mu(h), logvar

    @staticmethod
    def reparameterize(mu: torch.Tensor, logvar: torch.Tensor) -> torch.Tensor:
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mu + eps * std

    def decode(self, z: torch.Tensor, c: torch.Tensor, out_shape: tuple[int, ...]) -> torch.Tensor:
        out = self.dec(torch.cat([z, c.view(z.size(0), -1)], dim=-1))
        return out.view(out_shape)

    def forward(self, x: torch.Tensor, c: torch.Tensor):
        mu, logvar = self.encode(x, c)
        z = self.reparameterize(mu, logvar)
        recon = self.decode(z, c, x.shape)
        return recon, mu, logvar

    @torch.no_grad()
    def sample(
        self,
        cond: torch.Tensor,
        shower_shape: tuple[int, ...] = (45, 16, 9),
        device: str = "cuda",
    ) -> torch.Tensor:
        batch_size = cond.size(0)
        z = torch.randn(batch_size, self.latent_dim, device=device)
        cond = cond.to(device)
        return self.decode(z, cond, (batch_size, *shower_shape))


def cvae_loss(
    recon: torch.Tensor,
    target: torch.Tensor,
    mu: torch.Tensor,
    logvar: torch.Tensor,
    beta: float = 0.01,
):
    recon_loss = F.mse_loss(recon, target, reduction="mean")
    kl_loss = -0.5 * torch.mean(1.0 + logvar - mu.pow(2) - logvar.exp())
    total = recon_loss + beta * kl_loss
    return total, recon_loss.detach(), kl_loss.detach()


class ConditionalFlowMLP(nn.Module):
    """Conditional Flow-Matching velocity network v_theta(x_tau, tau, cond)."""

    def __init__(self, voxel_dim: int = 6480, cond_dim: int = 1, hidden_dim: int = 512):
        super().__init__()
        self.voxel_dim = voxel_dim
        self.cond_dim = cond_dim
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
        x_flat = x_tau.view(b, -1)
        tau_col = tau.view(b, 1)
        c_col = cond.view(b, -1)
        pred_v = self.net(torch.cat([x_flat, tau_col, c_col], dim=-1))
        return pred_v.view_as(x_tau)


def flow_matching_loss(model: nn.Module, x0: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
    b = x0.size(0)
    tau = torch.rand(b, 1, device=x0.device)
    eps = torch.randn_like(x0)
    view_shape = (b,) + (1,) * (x0.ndim - 1)
    t_b = tau.view(view_shape)
    x_tau = (1.0 - t_b) * x0 + t_b * eps
    target_v = eps - x0
    pred_v = model(x_tau, tau, cond)
    return F.mse_loss(pred_v, target_v, reduction="mean")