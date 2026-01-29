# Simple Multilayer Neural Network for P300 Signal Classification

## Overview
This project implements a simple multilayer neural network (MLP) to classify P300 and non-P300 (nP300) signals in a Brain-Computer Interface (BCI) setting using time-frequency images.

## Network Architecture
- **Input Layer**: Flattened time-frequency images (64x64x3 = 12,288 features)
- **Hidden Layer**: 512 neurons with ReLU activation
- **Output Layer**: 2 neurons with Softmax activation (binary classification)

## Dataset
- **P300 signals**: 99 time-frequency images from `AI_ML/tf_images/p300/`
- **nP300 signals**: 99 time-frequency images from `AI_ML/tf_images/np300/`
- **Total samples**: 198 images
- **Image format**: JPG (resized to 64x64 RGB)

## Training Configuration
- **Optimizer**: Adam
- **Loss Function**: Categorical Cross-entropy
- **Epochs**: 20
- **Batch Size**: 32
- **Train/Test Split**: 80/20 (stratified)
- **Validation Split**: 10% of training data

## Results

### Training Progress (Epoch-by-Epoch)

| Epoch | Training Accuracy | Training Loss | Validation Accuracy | Validation Loss |
|-------|------------------|---------------|---------------------|-----------------|
| 1     | 0.4930          | 9.5689        | 0.6875             | 4.1811         |
| 2     | 0.4789          | 5.2026        | 0.6875             | 0.6319         |
| 3     | 0.5211          | 1.4926        | 0.3125             | 3.2067         |
| 4     | 0.5704          | 1.4597        | 0.6875             | 0.6739         |
| 5     | 0.4789          | 1.2982        | 0.6875             | 0.6243         |
| 6     | 0.4930          | 0.9456        | 0.3125             | 1.4551         |
| 7     | 0.5000          | 0.8103        | 0.6875             | 0.5946         |
| 8     | 0.4789          | 0.7818        | 0.3125             | 0.7016         |
| 9     | 0.5493          | 0.7174        | 0.3125             | 0.8164         |
| 10    | 0.6408          | 0.6322        | 0.6875             | 0.5746         |
| 11    | 0.4859          | 0.6623        | 0.3125             | 0.7648         |
| 12    | 0.5282          | 0.6719        | 0.7500             | 0.6219         |
| 13    | 0.5634          | 0.6531        | 0.8750             | 0.6022         |
| 14    | 0.6690          | 0.5951        | 0.3125             | 0.7674         |
| 15    | 0.6972          | 0.6078        | 0.8125             | 0.5660         |
| 16    | 0.7254          | 0.5941        | 0.4375             | 0.6809         |
| 17    | 0.7183          | 0.5814        | 0.8750             | 0.5693         |
| 18    | 0.7746          | 0.5791        | 0.7500             | 0.6324         |
| 19    | 0.5986          | 0.6133        | 0.8750             | 0.5920         |
| 20    | 0.7746          | 0.5641        | 0.8750             | 0.5496         |

### Final Test Performance
- **Test Accuracy**: 80.00%
- **Test Loss**: 0.5985

## Key Observations
1. The model shows significant improvement from initial accuracy (~49%) to final training accuracy (~77%)
2. Validation accuracy fluctuates but reaches 87.5% by the final epoch
3. The test accuracy of 80% indicates good generalization on unseen data
4. Some overfitting is present as indicated by the gap between training and validation loss in early epochs

## Requirements
```
tensorflow
numpy
scikit-learn
pillow
matplotlib
```

## Usage
```bash
# Activate virtual environment
source .venv/bin/activate

# Run the training script
python assignment1/mlp_p300_classifier.py
```

## File Structure
```
assignment1/
├── mlp_p300_classifier.py  # Main training script
└── README.md               # This file
```

## Future Improvements
- Implement early stopping to prevent overfitting
- Add data augmentation to increase dataset size
- Experiment with different architectures (more layers, different neuron counts)
- Add learning rate scheduling
- Implement k-fold cross-validation for more robust evaluation
- Save and load trained model weights
- Visualize confusion matrix and classification metrics
