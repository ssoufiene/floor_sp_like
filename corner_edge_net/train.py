import random
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Subset
from torch.cuda.amp import GradScaler

from corner_edge_net.dataset import edge_corner_dataset

train_dataset = edge_corner_dataset(root_dir='/content/montefloor_data/train')
val_dataset = edge_corner_dataset(root_dir='/content/montefloor_data/val')


def train_corner_edge_net(
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    device: torch.device,
    num_epochs: int = 50,
    lr: float = 1e-4
):
    model.to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr)
    criterion = nn.BCELoss()

    scaler = GradScaler()

    for epoch in range(num_epochs):
        model.train()
        train_loss = 0.0

        for imgs, corner_gt, edge_gt in train_loader:
            imgs = imgs.to(device, non_blocking=True)
            edge_gt = edge_gt.to(device, non_blocking=True)
            corner_gt = corner_gt.to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)

            corner_pred_logits, edge_pred_logits, edge_pred, corner_pred = model(imgs)
            loss_edge = criterion(edge_pred, edge_gt)
            loss_corner = criterion(corner_pred, corner_gt)
            loss = loss_edge + loss_corner

            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()

            train_loss += loss.item()

        train_loss /= len(train_loader)

        print(f"Epoch [{epoch+1}/{num_epochs}] "
              f"Train Loss: {train_loss:.4f} ")

    torch.save(model.state_dict(), "corner_edge_net.pth")
    print(" Training complete")


device = 'cuda'

train_loader = DataLoader(
    train_dataset,
    batch_size=8,
    shuffle=True,
    num_workers=4,
    pin_memory=True,
    persistent_workers=True,
    prefetch_factor=2,
)

val_loader = DataLoader(
    val_dataset,
    batch_size=8,
    shuffle=False,
    num_workers=4,
    pin_memory=True,
    persistent_workers=True,
)

train_corner_edge_net(
    model,
    train_loader,
    val_loader,
    device,
    num_epochs=20,
    lr=1e-4
)