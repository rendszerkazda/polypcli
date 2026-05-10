# PolypCLI

PolypCLI is the command-line software discussed in my thesis for binary colorectal polyp classification experiments.

It supports:

- CNN (ResNet50V2, TensorFlow/Keras) and ViT-B/16 (PyTorch)
- training, prediction, evaluation, and cross-validation
- Grad-CAM (CNN) and attention visualization (ViT)

## Important Disclaimer

This repository is for research and educational use only.

- It is **not** a medical device.
- It is **not** validated for clinical decision-making.
- It is **not** intended for deployment in a live clinical environment.

Please treat all outputs as experimental results only.

## Data Policy

- No real clinical images are included in this repository.
- A synthetic dummy data generator is provided for quick functional testing.

## 1) Download the Project

```bash
git clone https://github.com/rendszerkazda/polypcli.git
cd Polypcli
```

## 2) Installation

Create and activate a virtual environment, then install dependencies:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
```

## 3) Generate Dummy Data

Run:

```bash
python3 generate_dummy_data.py
```

This creates two synthetic datasets:

- `data/train|val|test/{0,1}` (default 512x512)
- `data_full/train|val|test/{0,1}` (default 224x224)

## 4) Example CLI Commands

Train:

```bash
python3 main.py train --model_type cnn --data_dir data --epochs 2
python3 main.py train --model_type vit --data_dir data_full --epochs 2
```

Predict:

```bash
python3 main.py predict --model_type cnn --model_path saved_models/<cnn_model_dir> --image_path data/test/0/<image>.png --gradcam --output_path output/cnn_gradcam.png
python3 main.py predict --model_type vit --model_path saved_models/<vit_model_dir> --image_path data_full/test/0/<image>.png --attention --output_path output/vit_attention.png
```

Evaluate:

```bash
python3 main.py evaluate --model_type cnn --model_path saved_models/<cnn_model_dir> --data_dir data --find_threshold --output_path output/eval_cnn.png
python3 main.py evaluate --model_type vit --model_path saved_models/<vit_model_dir> --data_dir data_full --find_threshold --output_path output/eval_vit.png
```

Cross-validation:

```bash
python3 main.py crossval --model_type cnn --data_dir data --output_path output/cv_cnn
python3 main.py crossval --model_type vit --data_dir data_full --output_path output/cv_vit
```

