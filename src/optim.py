import torch


def _depth(name):
    if name.startswith("head.norm."):
        return 4
    if name.startswith("stem."):
        return 0
    if name.startswith("stages."):
        return int(name.split(".")[1]) + 1
    
    raise ValueError(f'unknown backbone parameters {name!r}')

def build(model, *, backbone_lr, classifier_lr, weight_decay, backbone_weight_decay=None, layer_decay: float = 0.85):
    if backbone_weight_decay is None:
        backbone_weight_decay = weight_decay
    if backbone_lr < 0:
        raise ValueError("backbone_lr must be non-negative")
    if classifier_lr < 0:
        raise ValueError("classifer_lr must be positive")
    if weight_decay < 0:
        raise ValueError("weight_decay must be non-negative")
    if not 0.0 < layer_decay <= 1.0:
        raise ValueError("layer_decay must be in (0, 1)")
    
    backbone = {}
    classifier_decay = []
    classifier_no_decay = []
    
    for name, parameter in model.named_parameters():
        if not parameter.requires_grad:
            continue
        name = name.removeprefix("_orig_mod.")
        decay = parameter.ndim > 1 and not name.endswith(".bias")
        if name.startswith("head.fc."):
            if decay:
                classifier_decay.append(parameter)
            else:
                classifier_no_decay.append(parameter)
            continue
        backbone.setdefault((_depth(name), decay), []).append(parameter)
        
    max_depth = max(depth for depth, _ in backbone)
    groups = []
    for depth in sorted({depth for depth, _ in backbone}):
        scale = layer_decay ** (max_depth - depth)
        for decay in (True, False):
            params = backbone.get((depth, decay))
            if params:
                groups.append({
                    "params": params,
                    "lr": backbone_lr * scale,
                    "weight_decay": backbone_weight_decay if decay else 0.0
                })
    if classifier_decay:
        groups.append({
            "params": classifier_decay,
            "lr": classifier_lr,
            "weight_decay": weight_decay
        })
    if classifier_no_decay:
        groups.append({
            "params": classifier_no_decay,
            "lr": classifier_lr,
            "weight_decay": 0.0
        })
    
    return torch.optim.AdamW(groups, lr=backbone_lr, weight_decay=weight_decay)
