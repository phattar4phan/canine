import timm
import torch
from timm.data import ImageNetInfo, resolve_data_config
from torchvision import transforms

from config import ModelConfig


def count_parameters(model) -> int:
    return sum(parameter.numel() for parameter in model.parameters())

def build_model(config: ModelConfig, classes: list[str] | None = None) -> torch.nn.Module:
    inherit = config.pretrained and config.imagenet_head
    if inherit:
        synsets = ImageNetInfo().label_names()
        indices = [synsets.index(name.split("-")[0]) for name in classes or []]
        if len(indices) != config.num_classes or len(set(indices)) != config.num_classes:
            raise ValueError("Expected one unique ImageNet synset per breed")
    model = timm.create_model(
        config.name,
        pretrained=config.pretrained,
        num_classes=1000 if inherit else config.num_classes,
        drop_rate=config.drop_rate,
        drop_path_rate=config.drop_path_rate
    )
    
    if inherit:
        source = model.get_classifier().state_dict()
        model.reset_classifier(config.num_classes)
        model.get_classifier().load_state_dict({k: v[indices] for k, v in source.items()})
    return model

def checkpoint(model):
    data_config = resolve_data_config({}, model=model)
    mean = data_config["mean"]
    std = data_config["std"]
    interpolation = transforms.InterpolationMode[str(data_config["interpolation"]).upper()]
    crop_pct = float(data_config["crop_pct"])
    
    return mean, std, interpolation, crop_pct
