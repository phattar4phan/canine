from torchvision import transforms

from config import AugmentationConfig


def train_transform(augmentation: AugmentationConfig, *, image_size: int, mean, std, interpolation):
    if image_size <= 0:
        raise ValueError("image_size must be positive")
    
    return transforms.Compose([
        transforms.RandomResizedCrop(image_size, scale=(augmentation.crop_scale_min, augmentation.crop_scale_max), interpolation=interpolation),
        transforms.RandomHorizontalFlip(p=augmentation.horizontal_flip_p),
        transforms.ColorJitter(brightness=augmentation.color_jitter, contrast=augmentation.color_jitter, saturation=augmentation.color_jitter, hue=0.0),
        transforms.RandAugment(num_ops=augmentation.randaugment_num_ops, magnitude=augmentation.randaugment_magnitude, interpolation=interpolation),
        transforms.ToTensor(),
        transforms.Normalize(mean=mean, std=std),
        transforms.RandomErasing(p=augmentation.random_erasing_p)
    ]) # v2 give almost no benefit for this project, so stay on v1

def val_transform(image_size: int, mean, std, interpolation, crop_pct: float = 1.0, *, crop_mode: str = "center"):
    if image_size <= 0:
        raise ValueError("image_size must be positive")
    if not 0.0 < crop_pct <= 1.0:
        raise ValueError("crop_pct must be in (0, 1)")
    resize_size = round(image_size / crop_pct)
    
    return transforms.Compose([
        transforms.Resize((resize_size, resize_size) if crop_mode == "squash" else resize_size, interpolation=interpolation),
        transforms.CenterCrop(image_size),
        transforms.ToTensor(),
        transforms.Normalize(mean=mean, std=std)
    ])
