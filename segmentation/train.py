import random
import numpy as np
import torch
from torch.optim import AdamW
from torch.utils.data import DataLoader

from floorplan_reconstruction.segmentation.seg_dataset import mask_rcnn_dataset
from floorplan_reconstruction.segmentation.model import build_maskrcnn

val_dataset = mask_rcnn_dataset(root_dir='/content/montefloor_data/val')
train_dataset = mask_rcnn_dataset(root_dir='/content/montefloor_data/train')


def collate_fn(batch):
    return tuple(zip(*batch))


batch_size = 32
seed = 42
random.seed(seed)
np.random.seed(seed)
torch.manual_seed(seed)
torch.cuda.manual_seed_all(seed)

torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False

train_loader = DataLoader(
    train_dataset,
    batch_size=batch_size,
    shuffle=True,
    num_workers=0,
    collate_fn=collate_fn
)

val_loader = DataLoader(
    val_dataset,
    batch_size=batch_size,
    shuffle=False,
    num_workers=0,
    collate_fn=collate_fn
)


def setup_trainable_params(model):
    """
    Freeze backbone except first conv layer, keep ROI heads trainable.
    """
    for name, param in model.backbone.body.named_parameters():
        if "conv1" in name:
            param.requires_grad = True
        else:
            param.requires_grad = False

    for param in model.roi_heads.parameters():
        param.requires_grad = True

    params = [p for p in model.parameters() if p.requires_grad]
    return params


def train_maskrcnn(
    model,
    train_loader,
    val_loader,
    device,
    num_epochs=50,
    lr=1e-3,
    weight_decay=1e-4
):
    print("\n🔵 Start Training\n")
    model.to(device)

    params = setup_trainable_params(model)
    optimizer = AdamW(params, lr=lr, weight_decay=weight_decay)

    for epoch in range(num_epochs):
        print(f"\n========== Epoch {epoch+1}/{num_epochs} ==========")

        model.train()
        train_loss = 0.0

        for images, targets, scene_id in train_loader:
            images = [img.to(device) for img in images]
            targets = [{k: v.to(device) for k, v in t.items()} for t in targets]

            loss_dict = model(images, targets)
            loss = sum(loss_dict.values())

            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()

            train_loss += loss.item()

        train_loss /= len(train_loader)
        print(f"[TRAIN] loss = {train_loss:.4f}")

    torch.save(model.state_dict(), "maskrcnn_final.pth")
    print("✅ Training complete")


model = build_maskrcnn(num_object_classes=22)
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
model.to(device)

train_maskrcnn(
    model,
    train_loader,
    val_loader,
    device,
    num_epochs=20
)