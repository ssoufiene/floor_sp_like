import torch
import torch.nn as nn
from torchvision.models.detection import maskrcnn_resnet50_fpn
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
from torchvision.models.detection.mask_rcnn import MaskRCNNPredictor
from torchvision.models.detection.transform import GeneralizedRCNNTransform


def adapt_maskrcnn_to_4channels(model):
    """
    Adapt Mask R-CNN backbone to accept 4-channel input (density + normals RGB).
    """
    first_conv = model.backbone.body.conv1
    old_weight = first_conv.weight.data

    print("Original conv1:", old_weight.shape)

    extra_channel = old_weight.mean(dim=1, keepdim=True)
    new_weight = torch.cat([old_weight, extra_channel], dim=1)

    new_conv = nn.Conv2d(
        in_channels=4,
        out_channels=64,
        kernel_size=7,
        stride=2,
        padding=3,
        bias=False,
    )
    new_conv.weight.data = new_weight

    model.backbone.body.conv1 = new_conv

    print("Modified conv1:", new_conv.weight.shape)

    model.transform = GeneralizedRCNNTransform(
        min_size=(256,),
        max_size=256,
        image_mean=[0.485, 0.456, 0.406, 0.50],
        image_std=[0.229, 0.224, 0.225, 0.25],
    )

    return model


def build_maskrcnn(num_object_classes=22):
    """
    Build Mask R-CNN model.
    num_object_classes = number of foreground classes (WITHOUT background)
    """
    model = maskrcnn_resnet50_fpn(weights="DEFAULT")

    model = adapt_maskrcnn_to_4channels(model)

    num_classes = num_object_classes

    in_features_box = model.roi_heads.box_predictor.cls_score.in_features
    model.roi_heads.box_predictor = FastRCNNPredictor(
        in_features_box, num_classes
    )

    in_features_mask = model.roi_heads.mask_predictor.conv5_mask.in_channels
    model.roi_heads.mask_predictor = MaskRCNNPredictor(
        in_features_mask, 256, num_classes
    )

    return model