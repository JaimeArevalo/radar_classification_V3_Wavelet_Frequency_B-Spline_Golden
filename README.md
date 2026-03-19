# Radar Signal Classification Enhanced V3 (Optimized F-B-Spline Wavelet)

## Overview
This project implements an **optimized radar signal classification system** using Frequency B-Spline wavelet features with significant parameter reduction while maintaining high accuracy. The system is designed to classify different types of radar signals efficiently with a compact model architecture.

## 🚀 Key Optimizations

### **1. Wavelet Processing Optimization**
- **Reduced Scales**: From 7 scales to 4 scales (43% reduction)
- **Feature Selection**: Top 120 features using SelectKBest with f_classif
- **Result**: 276 coefficients → 120 coefficients (56% reduction)

### **2. Neural Architecture Optimization**
- **Reduced Layers**: 64 → 32 neurons (vs original 128→64)
- **Removed Layer**: Eliminated one dense layer
- **Optimized Dropout**: Reduced from 0.5 to 0.3
- **Result**: 238,983 parameters → 10,439 parameters (93.7% reduction)

### **3. Model Compression**
- **Quantization**: float32 → float16 conversion
- **Model Size**: 0.04 MB (96% size reduction)
- **Memory Usage**: Significantly reduced

## 📊 Performance Results

### **Final Metrics**
| Metric | Value |
|--------|-------|
| **Test Accuracy** | **97.93%** |
| **AM Signal Precision** | **100.0%** |
| **AM Signal Recall** | **97.26%** |
| **Final Loss** | **0.0806** |
| **Training Time** | **297.37s** |
| **Total Parameters** | **10,439** |
| **Model Size** | **0.04 MB** |

### **Comparison: Before vs After**
| Metric | Before | After | Improvement |
|--------|--------|-------|-------------|
| **Parameters** | 238,983 | 10,439 | **-93.7%** |
| **Model Size** | ~1MB | 0.04MB | **-96%** |
| **Features** | 276 | 120 | **-56%** |
| **Accuracy** | 99.43% | 97.93% | -1.5% |
| **AM Precision** | 98.77% | 100.0% | **+1.23%** |

## 🏗️ Architecture

### **Optimized Wavelet Processing**
```python
# Reduced scales for efficiency
scales = np.arange(1, 5)  # 4 scales instead of 7

# Feature selection for dimensionality reduction
selector = SelectKBest(f_classif, k=120)
```

### **Compact Neural Network**
```python
# Optimized architecture
Dense(64) → Dense(32) → Dense(7)
# Total: 10,439 parameters
```

## 🚀 Quick Start

### **1. Environment Setup**
```bash
# Create virtual environment
python3 -m venv venv_optimized
source venv_optimized/bin/activate

# Install dependencies
pip install -r requirements.txt
pip install PyWavelets
```

### **2. Run Training**
```bash
python3 main.py \
    --train_dataset /path/to/RadComOta2.45GHz.hdf5 \
    --epochs 30 \
    --batch_size 64 \
    --combine_am \
    --data_percentage 0.317 \
    --samples_per_class 25677
```

### **3. Model Compression (Optional)**
```bash
python scripts/model_compression.py
```

## 📁 Project Structure

```
best_Spline/
├── src/
│   ├── data_loader.py      # Optimized wavelet processing
│   ├── model.py           # Compact neural architecture
│   ├── train.py           # Training with optimization metrics
│   └── utils.py           # Visualization utilities
├── scripts/
│   └── model_compression.py # Additional compression techniques
├── results/
│   ├── logs/              # Training logs and metrics
│   ├── models/            # Saved models (optimized)
│   └── plots/             # Performance visualizations
├── main.py                # Main execution script
└── requirements.txt       # Dependencies
```

## 🔧 Key Features

### **Optimized Signal Processing**
- **Frequency B-Spline Wavelet**: Efficient feature extraction
- **Feature Selection**: Automatic selection of most discriminative features
- **Dimensionality Reduction**: 56% reduction in feature space

### **Compact Neural Architecture**
- **Efficient Design**: Minimal parameters with maximum performance
- **Regularization**: Optimized dropout and batch normalization
- **Fast Inference**: Ultra-lightweight model for real-time applications

### **Advanced Analytics**
- **Performance Metrics**: Comprehensive evaluation across all signal types
- **AM Signal Analysis**: Specialized analysis for AM signal classification
- **Model Compression**: Additional size reduction techniques

## 📈 Performance Analysis

### **Signal Classification Results**
- **Overall Accuracy**: 97.93%
- **AM Signals**: 100% precision, 97.26% recall
- **Training Time**: 297.37 seconds
- **Model Efficiency**: 0.04 MB model size

### **Memory and Computational Benefits**
- **93.7% parameter reduction**
- **96% model size reduction**
- **56% feature reduction**
- **Maintained >95% accuracy**

## 🎯 Use Cases

### **Edge Computing**
- **IoT Devices**: Ultra-lightweight model for embedded systems
- **Real-time Processing**: Fast inference for live signal analysis
- **Resource-Constrained Environments**: Minimal memory and computational requirements

### **Radar Signal Analysis**
- **Military Applications**: Efficient classification of radar signals
- **Telecommunications**: Signal type identification
- **Research**: Academic and industrial signal processing

## 🔬 Technical Details

### **Wavelet Configuration**
- **Type**: Frequency B-Spline (fbsp)
- **Scales**: 4 scales (optimized from 7)
- **Features**: 120 selected coefficients
- **Processing**: Efficient numpy-based implementation

### **Neural Network Architecture**
- **Input Layer**: 120 features
- **Hidden Layers**: 64 → 32 neurons
- **Output Layer**: 7 classes
- **Regularization**: Dropout (0.3), BatchNorm
- **Optimizer**: Adam (lr=0.0005)

### **Training Configuration**
- **Epochs**: 30
- **Batch Size**: 64
- **Loss Function**: Sparse Categorical Crossentropy
- **Early Stopping**: Patience=15
- **Class Weights**: Balanced training

## 📊 Results Visualization

The project includes comprehensive visualization tools:
- **Confusion Matrix**: Detailed classification performance
- **Training History**: Learning curves and convergence
- **Signal Analysis**: Individual signal type performance
- **Optimization Metrics**: Before/after comparisons

## 🤝 Contributing

1. Fork the repository
2. Create a feature branch
3. Implement optimizations
4. Test with the provided dataset
5. Submit a pull request

## 📄 License

This project is licensed under the MIT License - see the LICENSE file for details.

## 🙏 Acknowledgments

- **Frequency B-Spline Wavelet**: Advanced signal processing technique
- **Feature Selection**: Optimized dimensionality reduction
- **Model Compression**: Efficient neural network design
- **Performance Optimization**: Balanced accuracy and efficiency

---

**Note**: This optimized version maintains high accuracy while dramatically reducing computational requirements, making it ideal for deployment in resource-constrained environments.
