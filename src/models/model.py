import torch.nn as nn
from torchvision.models import efficientnet_b0

def build_model(num_classes):
    model = efficientnet_b0(pretrained=True)

    for param in model.parameters():
        param.requires_grad = False

    model.classifier[1] = nn.Linear(
        model.classifier[1].in_features,
        num_classes
    )
    return model
