import timm
import torch
from timm.data import resolve_data_config

from torchvision import transforms
from config import ModelConfig

def count_parameters(model) -> int:
    return sum(parameter.numel() for parameter in model.parameters())

def build_model(config):
    model = timm.create_model(
        config.name,
        pretrained=config.pretrained,
        num_classes=config.num_classes,
        drop_rate=config.drop_rate,
        drop_path_rate=config.drop_path_rate
    )
    
    return model

def checkpoint(model):
    data_config = resolve_data_config({}, model=model)
    mean = data_config["mean"]
    std = data_config["std"]
    interpolation = transforms.InterpolationMode[str(data_config["interpolation"]).upper()]
    crop_pct = float(data_config["crop_pct"])
    
    return mean, std, interpolation, crop_pct