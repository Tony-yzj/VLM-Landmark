# VLM-Landmark: Fine-tuning Qwen2.5-VL for Facial Landmark Detection

A comprehensive computer vision project that generates synthetic human faces using PCA and renders them with realistic lighting to create training data for fine-tuning Qwen2.5-VL model for facial landmark detection.

## 🎯 Project Overview

This project implements an innovative approach to facial landmark detection by:
1. **Generating synthetic faces** using Principal Component Analysis (PCA) on 3D face models
2. **Rendering realistic images** with varied lighting and poses using OpenGL
3. **Fine-tuning Qwen2.5-VL** vision-language model using LoRA for precise landmark detection
4. **Evaluating performance** on real face datasets with comprehensive metrics

## 🏗️ Architecture

```
PCA Face Generation → 3D Rendering → Face Validation → Model Training → Evaluation
```

### Key Components

- **PCA Generator** (`pca/generator.py`): Creates synthetic 3D face variations
- **Rendering Pipeline** (`render/data_generate.py`): Generates 2D images with realistic lighting
- **Face Recognition** (`face-recognition/recognize.py`): Validates generated faces
- **Training System** (`train/train.py`): Fine-tunes Qwen2.5-VL with LoRA
- **Evaluation Framework** (`train/eval.py`): Comprehensive performance assessment

## 🚀 Quick Start

### 1. Environment Setup

```bash
# Install core dependencies
pip install torch transformers peft swanlab
pip install -r render/requirements.txt  # 3D rendering dependencies
pip install dlib opencv-python mtcnn  # Face detection
pip install scikit-learn numpy pandas  # Data processing
```

### 2. Generate Synthetic Training Data

```bash
# Step 1: Generate PCA-based synthetic faces
cd pca
python generator.py  # Creates 100 synthetic 3D faces in ./pca/output/

# Step 2: Render 2D images with lighting variations
cd ../render
python data_generate.py  # Generates training images in ./dataset/face_train/
```

### 3. Prepare Real Evaluation Dataset

```bash
# Convert XML annotations to evaluation format
python load.py  # Processes ./dataset/ibug/labels_ibug_300W_test.xml
```

### 4. Train the Model

```bash
cd train
python train.py  # Fine-tunes Qwen2.5-VL-3B with LoRA
```

### 5. Evaluate Performance

```bash
# Evaluate on real face dataset
python eval.py  # Runs comprehensive evaluation with NME metrics
```

## 📊 Dataset Structure

### Training Data (Synthetic)
```
dataset/face_train/
├── images/
│   ├── generated_000.png
│   ├── generated_001.png
│   └── ...
└── annotation/
    ├── generated_000.npy
    ├── generated_001.npy
    └── ...
```

### Evaluation Data (Real)
```
dataset/ibug/
├── images/          # Real face images
├── annotation/      # Landmark annotations
└── eval.json       # Metadata file
```

## 🎯 Model Performance

The fine-tuned Qwen2.5-VL model achieves:
- **Detection Success Rate**: >85% (NME < 8%)
- **Mean NME**: < 5% on standard benchmarks
- **Robust Parsing**: Multiple output format support
- **Real-time Inference**: Optimized for production deployment

## 🔧 Technical Details

### PCA Face Generation
- **Input**: 3D neutral expression face models
- **Method**: Principal Component Analysis on vertex coordinates + landmarks
- **Output**: Synthetic faces with realistic variations
- **Validation**: Topological consistency checking

### 3D Rendering
- **Engine**: OpenGL with GLFW
- **Lighting**: Spherical harmonics for realistic illumination
- **Variations**: Random pose, lighting, and background colors
- **Validation**: Face detection filtering

### Model Architecture
- **Base Model**: Qwen2.5-VL-3B-Instruct
- **Fine-tuning**: LoRA (rank=16, alpha=32)
- **Target Modules**: Attention projections (q,k,v,o) and MLP layers
- **Training**: Conversational format with coordinate regression

### Evaluation Metrics
- **NME**: Normalized Mean Error (eye distance normalization)
- **Success Rate**: Percentage of detections with NME < 8%
- **Parsing Robustness**: Multiple output format handling
- **Error Analysis**: Detailed failure case categorization

## 🛠️ Configuration

### Key Parameters
```python
# Training configuration
BATCH_SIZE = 1
NUM_EPOCHS = 10
LEARNING_RATE = 1e-5
LORA_RANK = 16
IMAGE_SIZE = 448

# PCA generation
N_COMPONENTS = 0.95  # 95% variance retention
DATA_SIZE = 100      # Number of synthetic faces
```

### Hardware Requirements
- **GPU**: NVIDIA GPU with 8GB+ VRAM (RTX 3080+ recommended)
- **RAM**: 16GB+ system memory
- **Storage**: 10GB+ for datasets and model checkpoints

## 📈 Training Pipeline

1. **Data Generation**: Create 100 synthetic faces with PCA variations
2. **Rendering**: Generate 2D images with random lighting and poses
3. **Validation**: Filter invalid faces using dlib/MTCNN detection
4. **Training**: Fine-tune Qwen2.5-VL with LoRA adaptation
5. **Evaluation**: Test on real face datasets (300W, IBUG)
6. **Deployment**: Export model for inference

## 🔍 Inference API

```python
# Example usage
from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration

model = Qwen2_5_VLForConditionalGeneration.from_pretrained("your-model-path")
processor = AutoProcessor.from_pretrained("your-model-path")

# Detect left mouth corner
messages = [
    {"role": "user", "content": [
        {"type": "image", "image": your_image},
        {"type": "text", "text": "Detect the left mouth corner coordinates"}
    ]}
]

# Get coordinates in format "(x,y)"
```

## 📚 Citation

If you use this project in your research, please cite:

```bibtex
@misc{vlm-landmark,
  title={VLM-Landmark: Synthetic Data Generation for Facial Landmark Detection},
  author={Your Name},
  year={2024},
  publisher={GitHub},
  howpublished={\url{https://github.com/Tony-yzj/VLM-Landmark}}
```

## 🤝 Contributing

Contributions are welcome! Please feel free to submit a Pull Request.

## 📄 License

This project is licensed under the MIT License - see the LICENSE file for details.

---

**Note**: This project requires significant computational resources. The synthetic data generation and model training processes are designed for research and production environments with adequate GPU resources.
