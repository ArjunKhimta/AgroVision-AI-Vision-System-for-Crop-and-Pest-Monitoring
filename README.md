<div align="center">

# 🌾 AgroVision AI

**An AI-powered crop advisory system that detects leaf diseases, identifies farm pests and recommends crops from soil data, all in one Streamlit app.**

![Python](https://img.shields.io/badge/Python-3.9%2B-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?logo=pytorch&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-F7931E?logo=scikitlearn&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-FF4B4B?logo=streamlit&logoColor=white)
![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)

</div>

---

## Table of Contents

- [Overview](#overview)
- [Features](#features)
- [How It Works](#how-it-works)
- [Project Structure](#project-structure)
- [Models](#models)
- [Datasets](#datasets)
- [Getting Started](#getting-started)
- [Usage](#usage)
- [Retraining the Models](#retraining-the-models)
- [Roadmap](#roadmap)
- [Authors](#authors)
- [License](#license)

## Overview

Crop losses from disease and pests are often caught too late, and choosing the right crop for a field usually depends on expert knowledge that many farmers can't easily access. **AgroVision AI** brings three independent models together behind one decision engine:

1. **Crop disease detection**: a CNN classifies a leaf photo into one of **38** PlantVillage health/disease classes.
2. **Pest identification**: a fine-tuned CNN recognises **15** common farm insect species.
3. **Crop recommendation**: a Random Forest suggests the best of **22** crops from seven soil and climate readings.

The decision engine combines all three predictions into a single, plain-language advisory.

## Features

- 🍃 **Leaf disease classification**: MobileNetV2 transfer learning on PlantVillage
- 🐛 **Pest identification**: EfficientNet-B0, fully fine-tuned with class-weighted loss for imbalanced data
- 🌱 **Soil-based crop recommendation**: Random Forest (300 trees) on N, P, K, temperature, humidity, pH and rainfall
- 🧠 **Unified decision engine**: merges all three outputs into one recommendation and advisory
- 🖥️ **Interactive web UI**: upload images and enter soil values in a Streamlit app
- ⚡ **Runs on CPU or GPU**: the device is picked automatically at inference time
- 🧩 **Modular design**: each model trains and loads independently, so any one can be retrained or swapped

## How It Works

```mermaid
flowchart LR
    A[🍃 Leaf image] --> B[MobileNetV2<br/>disease classifier]
    C[🐛 Pest image] --> D[EfficientNet-B0<br/>pest classifier]
    E[🧪 Soil & climate values] --> F[StandardScaler +<br/>Random Forest]
    B --> G{Decision engine}
    D --> G
    F --> G
    G --> H[📋 Recommended crop<br/>Disease · Pest · Advisory]
```

The advisory logic in [`app/decision_engine.py`](app/decision_engine.py) works as follows:

- If the leaf is **not healthy** → recommend applying a suitable disease treatment.
- Otherwise, if a **pest** is detected → recommend pest-control measures.
- Otherwise → report that the crop looks healthy.

## Project Structure

```
AgroVision-AI-Vision-System-for-Crop-and-Pest-Monitoring/
├── main.py                      # Streamlit web app (entry point)
├── app/
│   ├── __init__.py
│   └── decision_engine.py       # Loads all models, runs predictions, builds the advisory
├── training/
│   ├── train_crop_disease.py    # Trains the MobileNetV2 leaf-disease model
│   ├── train_pest.py            # Fine-tunes the EfficientNet-B0 pest model
│   ├── train_soil.py            # Trains the Random Forest crop recommender + scaler
│   └── explore_dataset.py       # Class counts and sample grid for PlantVillage
├── models/                      # Trained weights used by the app
│   ├── crop_disease/best_model.pth
│   ├── pest/best_model.pth
│   └── soil/
│       ├── soil_model.pkl
│       └── scaler.pkl
├── data/                        # Datasets (not committed, see "Datasets")
├── requirements.txt
├── LICENSE
└── README.md
```

## Models

| Module | Architecture | Training setup | Output |
|---|---|---|---|
| Crop disease | MobileNetV2 (ImageNet pre-trained, backbone frozen) | 224×224 input, Adam (lr 3e-4), 12 epochs, mixed precision, flip/rotate/colour-jitter augmentation | 38 classes |
| Pest detection | EfficientNet-B0 (ImageNet pre-trained, fully fine-tuned) | 224×224 input, Adam (lr 1e-4, weight decay 1e-4), 30 epochs, inverse-frequency class weights, strong augmentation | 15 classes |
| Crop recommendation | Random Forest, 300 trees | StandardScaler, stratified 80/20 split | 22 crops |

All image models use an 80/20 train/validation split, and the checkpoint with the best validation accuracy is saved.

## Datasets

The datasets are **not included** in this repository because of their size. Download them from Kaggle and arrange them like this:

```
data/
├── crop_disease/
│   └── PlantVillage_Color/      # the "color" folder from PlantVillage, one sub-folder per class
├── pest/
│   └── farm_insects/            # one sub-folder per insect class
└── soil/
    └── Crop_recommendation.csv
```

| Dataset | Used for | Source |
|---|---|---|
| PlantVillage | Leaf disease classification | [Kaggle](https://www.kaggle.com/datasets/abdallahalidev/plantvillage-dataset) |
| Dangerous Farm Insects | Pest identification | [Kaggle](https://www.kaggle.com/datasets/tarundalal/dangerous-insects-dataset) |
| Crop Recommendation | Soil-based crop recommendation | [Kaggle](https://www.kaggle.com/datasets/atharvaingle/crop-recommendation-dataset) |

> **Note:** The app reads its disease and pest class names from the `PlantVillage_Color/` and `farm_insects/` folder names. Download those two datasets before you launch the app, even if you only use the pre-trained weights.

## Getting Started

### Prerequisites

- Python 3.9 or newer
- (Optional) An NVIDIA GPU with CUDA for faster training. Inference runs fine on CPU.

### Installation

```bash
git clone https://github.com/ArjunKhimta/AgroVision-AI-Vision-System-for-Crop-and-Pest-Monitoring.git
cd AgroVision-AI-Vision-System-for-Crop-and-Pest-Monitoring

python -m venv venv
source venv/bin/activate          # Windows: venv\Scripts\activate

pip install -r requirements.txt
```

Then place the datasets in `data/` as shown [above](#datasets).

## Usage

### Web app

```bash
streamlit run main.py
```

Open the URL Streamlit prints (usually `http://localhost:8501`), then:

1. Upload a **leaf image** and a **pest image** (JPG or PNG).
2. Enter the **soil and climate values**: N, P, K, temperature, humidity, pH and rainfall.
3. Click **Run AI Analysis** to see the recommended crop, detected disease, detected pest and the advisory.

### Command line

The decision engine can also be run on its own. It asks for the soil values in the terminal and reads `test_leaf.jpg` and `test_pest.jpg` from the project root:

```bash
cd app
python decision_engine.py
```

## Retraining the Models

Each training script works from any directory and writes its output into `models/`:

```bash
python training/train_crop_disease.py   # -> models/crop_disease/best_model.pth
python training/train_pest.py           # -> models/pest/best_model.pth
python training/train_soil.py           # -> models/soil/soil_model.pkl, scaler.pkl
```

`training/explore_dataset.py` prints per-class image counts for PlantVillage and shows a grid of sample leaves.

## Roadmap

- [ ] Real-time, camera-based crop monitoring
- [ ] Mobile app for farmers in the field
- [ ] Live weather data in place of manual climate inputs
- [ ] Disease severity estimation, not just disease type

## Authors

- **Arjun Singh Khimta**: [GitHub](https://github.com/ArjunKhimta) · [LinkedIn](https://www.linkedin.com/in/arjunsinghkhimta)
- **Akshit Sharma**

## License

This project is licensed under the [MIT License](LICENSE).

The datasets are the property of their respective creators and are subject to their own licenses on Kaggle.
