# Assignment 2: Multi-Layer Neural Networks for P300 Classification

## Overview
Multi-layer neural network implementation for P300 signal classification exploring gradient descent variants and regularization techniques.

## Dataset
- **Training**: 2,878 samples (479 P300 + 2,399 nP300) 
- **Test**: 2,878 samples (same distribution)
- **Features**: 140 temporal/frequency features
- **Challenge**: 1:5 class imbalance

## Tasks

### Task 1: Multi-Layer Neural Network Classifier
**File:** [task1_mlp_classifier.py](task1_mlp_classifier.py)

**Architecture:** 256→128→64→2 with Dropout(0.3)  
**Training:** 50 epochs, batch_size=32, Adam optimizer

**Results:**
- Training Accuracy: **94.55%**
- Test Accuracy: **73.19%**
- P300 Sensitivity: **13.96%** (poor due to class imbalance)
- nP300 Specificity: **85.04%**
- Confusion Matrix: `[[2041, 359], [413, 67]]`

**Key Finding:** Model biased toward majority class (nP300). Class balancing techniques needed.

**Output:** 9-panel visualization in `task1_mlp_performance.png`

### Task 2: Stochastic vs Batch Gradient Descent
**File:** [task2_sgd_vs_batch.py](task2_sgd_vs_batch.py)

**Architecture:** 128→64→2  
**Training:** 10 epochs with weight extraction at epoch 5

| Method | Batch Size | Test Accuracy |
|--------|-----------|---------------|
| SGD | 1 | ~82-83% |
| Batch GD | 2,878 (full) | **82.99%** |

**Weight Analysis (Epoch 5):**

*Hidden1 → Hidden2 (128×64):*
- SGD: Mean=-0.028, Std=0.116
- Batch GD: Mean=-0.001, Std=0.102
- **Correlation: -0.007** (essentially uncorrelated)

*Hidden2 → Output (64×2):*
- SGD: Mean=-0.014, Std=0.146
- Batch GD: Mean=0.018, Std=0.163
- **Correlation: -0.043** (negative correlation)

**Key Finding:** SGD and Batch GD learn completely different weight configurations despite similar final performance. Batch GD produces more stable, lower-variance weights.

**Output:** 16-panel visualization in `task2_sgd_vs_batch_comparison.png`

---

### Task 3: L1/L2 Regularization Comparison (Elastic Net)
**File:** [task3_regularization_comparison.py](task3_regularization_comparison.py)

**Objective:** Compare L1 (Lasso), L2 (Ridge), and Elastic Net regularization effects on neural network weights.

**Four Models Trained:**
1. **No Regularization**: Baseline
2. **L1 (Lasso)**: `kernel_regularizer=l1(λ)`
3. **L2 (Ridge)**: `kernel_regularizer=l2(λ)`
4. **Elastic Net**: `kernel_regularizer=l1_l2(l1=λ, l2=λ)`

**Regularization Parameters:**
- L1 λ = 0.0001
- L2 λ = 0.0001
- *Note: Lower λ values than typical to prevent severe underfitting*

**Architecture:**
```
Input (140 features)
    ↓
Dense(128, ReLU) + Regularization
### Task 3: L1/L2 Regularization Comparison (Elastic Net)
**File:** [task3_regularization_comparison.py](task3_regularization_comparison.py)

**Architecture:** 128→64→2 with regularization (λ=0.0001)  
**Training:** 30 epochs, batch_size=32

**Results:**

| Method | Test Accuracy | Sparsity | L1 Norm | L2 Norm |
|--------|--------------|----------|---------|---------|
| No Regularization | 74.72% | 0.65% | 1556.70 | 13.87 |
| L1 (Lasso) | 75.24% | **4.10%** | 960.91 | 9.80 |
| L2 (Ridge) | 73.47% | 0.66% | 1428.46 | 12.71 |
| **Elastic Net** | **76.32%** | **3.91%** | **910.78** | **9.24** |

**Key Findings:**
- **Elastic Net achieved best accuracy (76.32%)** while maintaining sparsity
- L1 increased sparsity **6.3×** (0.65% → 4.10%) vs no regularization
- L2 reduced weight magnitudes (L2 norm: 13.87 → 12.71)
- Elastic Net combined benefits: high sparsity + controlled magnitudes

**Regularization Effects:**
- **L1**: Drives weights to zero → sparsity, feature selection
- **L2**: Shrinks all weights proportionally → prevents overfitting
- **Elastic Net**: Best of both worlds for this dataset

**Output:** 16-panel visualization in
---

## Usage

### Task 1: Basic MLP Classifier
```bash
python assignment2/task1_mlp_classifier.py
```
**Runtime:** ~5-8 minutes
**Output:** Comprehensive performance analysis with 9 visualizations

### Task 2: SGD vs Batch GD
## Usage

```bash
# Task 1: MLP Classifier (~5-8 min)
python assignment2/task1_mlp_classifier.py

# Task 2: SGD vs Batch GD (~8-12 min)
python assignment2/task2_sgd_vs_batch.py

# Task 3: Regularization (~15-20 min)
python assignment2/task3_regularization_comparison.py
```

**Requirements:** tensorflow, numpy, pandas, matplotlib, seaborn, scikit-learn  
**Note:** CPU-only execution (GPU disabled)
**Mathematical Formulations:**
- **L1 (Lasso)**: `Loss = CrossEntropy + λ Σ|w|`
- **L2 (Ridge)**: `Loss = CrossEntropy + λ Σw²`
- **Elastic Net**: `Loss = CrossEntropy + λ₁Σ|w| + λ₂Σw²`

**Effects:**
- **L1**: Gradient is constant → drives weights to exactly zero → sparsity
- **L2**: Gradient proportional to weight → shrinks all weights proportionally
- **Elastic Net**: Combines both → sparse + small weights

**When to Use:**
- **L1**: Feature selection, interpretability, high-dimensional data
- **L2**: Multicollinearity, general regularization, stable predictions
- **Elastic Net**: When both sparsity and magnitude control needed

---

## Expected Results

### Task 1: Classification Performance
- **Expected accuracy**: 80-90%
- **Key challenge**: Class imbalance (1:5 ratio)
- **Evaluation focus**: Sensitivity (P300 detection) and specificity

### Task 2: SGD vs Batch GD
- **Weight correlation**: Low to moderate (0.1-0.5)
- **SGD**: Higher variance, faster initial convergence
- **Batch GD**: Smoother curves, more stable final weights
- **Performance**: Similar final accuracy despite different paths

### Task 3: Regularization
- **Sparsity**: L1 > Elastic Net > L2 > No Reg
- **Accuracy**: Depends on λ value
  - Too high → underfitting
## Key Insights

### Task 1: Class Imbalance Problem
- Model achieved 94.55% training accuracy but only 73.19% test accuracy
- P300 sensitivity is critically low (13.96%) due to 1:5 class imbalance
- **Solution needed**: Class weights, SMOTE, or threshold tuning

### Task 2: Optimization Dynamics
- SGD and Batch GD produce **uncorrelated weights** (r = -0.007)
- Despite different paths, both achieve similar performance (~83%)
- Batch GD weights have lower variance and more stability

### Task 3: Regularization Trade-offs
- **Elastic Net wins** with 76.32% accuracy
- L1 creates sparsity (6× more sparse than baseline)
- L2 reduces overall weight magnitudes
- Proper λ selection is critical (0.0001 worked well here)