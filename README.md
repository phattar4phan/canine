## Project
This is "Canine", the project is about classifying dog breeds using Stanford Dogs Dataset.

I chose Standford Dogs because it has ~20k images of 120 different breeds of dog. That's very convenience, it elimated every problems I thought about in my head about preparing the dataset.

This is experimental btw. It should be fun to test its accuracy.

<img src="./screenshot.png" alt="screenshot_example">

## Setup
```bash
git clone https://github.com/phattar4phan/canine.git
cd canine
```

## Training
```bash
uv sync # install required package
uv run src/train.py # train
uv run src/evaluate.py # evaluate
uv run src/export.py # export
```

## Browser
To run locally via browser run the following commands:
```bash
cd website/
python3 -m http.server 8000
```
This will serve the webapp via port 8000, thats easy or you can visit https://canine.phattar4phan.workers.dev/ and it will run live. The model run is using vLLM/wasm so that's still local.

## Dataset
Following https://vision.stanford.edu/aditya86/ImageNetDogs/:
| Property | Value |
| :--- | :--- |
| Total images | 20,580 |
| Training images | 12,000 |
| Testing images | 8,580 |
| Classes | 120 |
| Average training images per class | 100 |
| Primary metric | Top-1 accuracy |

## Model
I will use ConvNeXt V2-Tiny which has total parameters count of 28.6M and fits comfortably in my own hardware. (This is the main limitation for me)

| Hyperparameter | Recommended value |
| :--- | :--- |
| Initialization | ImageNet-22K fine-tuned pretrained weights |
| Input resolution | 224 to 384 progressive resizing |
| Physical batch size | 4-8 at 224, 1-4 at 384 |
| Effective batch size | 32 |
| Epochs | 80-100 (80 by default)|
| Optimizer | AdamW |
| Backbone learning rate | 5e-5 |
| Classifier learning rate | 5e-4 |
| Minimum learning rate | 1e-6 |
| Layer-wise LR decay | 0.85 |
| Weight decay | 0.05 |
| LR scheduler | Cosine annealing |
| Warmup | 5 epochs |
| Dropout | 0.2 |
| Drop path | 0.1 |
| Label smoothing | 0.05 |
| Mixup alpha | 0.2 |
| CutMix alpha | 0.5 |
| Mixup/CutMix probability | 0.5 |
| EMA decay | 0.999 |
| Gradient clipping | 1.0 |
| Training precision | BF16 AMP or FP16 AMP |
| Inference precision | FP32, FP16, optional INT8 |
| Early stopping patience | 15 epochs |
| Checkpoint metric | Validation top-1 accuracy |
| Random seed | 42 |