import argparse
import os
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from src.dataset import ShowerForgeDataset
from src.models import ConditionalFlowMLP, ConditionalVAE, cvae_loss, flow_matching_loss


def parse_args():
    parser = argparse.ArgumentParser(description="Train ShowerForge models")
    parser.add_argument("--model", type=str, choices=["cvae", "flow"], default="flow")
    parser.add_argument("--hdf5_path", type=str, default="/content/dataset_2_1.hdf5")
    parser.add_argument("--shower_key", type=str, default="showers")
    parser.add_argument("--energy_key", type=str, default="incident_energies")
    parser.add_argument("--ckpt_dir", type=str, default="/content/drive/MyDrive/ShowerForge/outputs/checkpoints")
    parser.add_argument("--max_events", type=int, default=10000)
    parser.add_argument("--batch_size", type=int, default=128)
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--beta", type=float, default=0.01)
    return parser.parse_args()


def main():
    args = parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    os.makedirs(args.ckpt_dir, exist_ok=True)

    dataset = ShowerForgeDataset(
        hdf5_path=args.hdf5_path,
        shower_key=args.shower_key,
        energy_key=args.energy_key,
        max_events=args.max_events,
    )
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=True, num_workers=2, pin_memory=True)

    sample_x, sample_c = dataset[0]
    dim = sample_x.numel()
    cond_dim = sample_c.numel()

    if args.model == "cvae":
        model = ConditionalVAE(input_dim=dim, cond_dim=cond_dim).to(device)
        prefix = "cvae_ep"
    else:
        model = ConditionalFlowMLP(voxel_dim=dim, cond_dim=cond_dim).to(device)
        prefix = "flow_mlp_ep"

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)

    for epoch in range(1, args.epochs + 1):
        model.train()
        running_loss = 0.0

        for x, c in tqdm(loader, desc=f"{args.model.upper()} Epoch {epoch:02d}/{args.epochs:02d}", leave=False):
            x, c = x.to(device), c.to(device)
            optimizer.zero_grad()

            if args.model == "cvae":
                recon, mu, logvar = model(x, c)
                loss, _, _ = cvae_loss(recon, x, mu, logvar, beta=args.beta)
            else:
                loss = flow_matching_loss(model, x, c)

            if torch.isnan(loss):
                raise RuntimeError(f"NaN loss at epoch {epoch}")

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            running_loss += loss.item()

        avg_loss = running_loss / len(loader)
        print(f"Epoch {epoch:02d}/{args.epochs:02d} | Loss: {avg_loss:.5f}")

        ckpt_path = os.path.join(args.ckpt_dir, f"{prefix}{epoch:02d}.pt")
        torch.save(
            {
                "epoch": epoch,
                "model_type": args.model,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "loss": avg_loss,
            },
            ckpt_path,
        )


if __name__ == "__main__":
    main()