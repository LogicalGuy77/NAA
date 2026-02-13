"""
Task 1: Multi-Layer Neural Network for P300 Classification
Using CSV data with train/test splits already provided
"""

import os
os.environ['CUDA_VISIBLE_DEVICES'] = '-1'  # Force CPU usage

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout
from tensorflow.keras.utils import to_categorical
from sklearn.metrics import confusion_matrix, classification_report, accuracy_score
import seaborn as sns

# Paths to CSV files
P300_TRAIN = '/home/harshit/coding/LNMIIT/NNA/AI_ML/tf_images/S1_p300_Train.csv'
NP300_TRAIN = '/home/harshit/coding/LNMIIT/NNA/AI_ML/tf_images/S1_np300_Train.csv'
P300_TEST = '/home/harshit/coding/LNMIIT/NNA/AI_ML/tf_images/S1_p300_Test.csv'
NP300_TEST = '/home/harshit/coding/LNMIIT/NNA/AI_ML/tf_images/S1_np300_Test.csv'

print("="*70)
print("Task 1: Multi-Layer Neural Network for P300 Classification")
print("="*70)

# Load training data
print("\nLoading training data...")
p300_train = pd.read_csv(P300_TRAIN, header=None).values
np300_train = pd.read_csv(NP300_TRAIN, header=None).values

print(f"P300 training samples: {p300_train.shape[0]}")
print(f"nP300 training samples: {np300_train.shape[0]}")
print(f"Features per sample: {p300_train.shape[1]}")

# Load test data
print("\nLoading test data...")
p300_test = pd.read_csv(P300_TEST, header=None).values
np300_test = pd.read_csv(NP300_TEST, header=None).values

print(f"P300 test samples: {p300_test.shape[0]}")
print(f"nP300 test samples: {np300_test.shape[0]}")

# Combine data
X_train = np.vstack([p300_train, np300_train])
y_train = np.hstack([np.ones(len(p300_train)), np.zeros(len(np300_train))])

X_test = np.vstack([p300_test, np300_test])
y_test = np.hstack([np.ones(len(p300_test)), np.zeros(len(np300_test))])

# Shuffle training data
shuffle_idx = np.random.permutation(len(X_train))
X_train = X_train[shuffle_idx]
y_train = y_train[shuffle_idx]

# Normalize data
print("\nNormalizing data...")
mean = X_train.mean(axis=0)
std = X_train.std(axis=0)
std[std == 0] = 1  # Avoid division by zero

X_train = (X_train - mean) / std
X_test = (X_test - mean) / std

# One-hot encode labels
y_train_cat = to_categorical(y_train, num_classes=2)
y_test_cat = to_categorical(y_test, num_classes=2)

print(f"\nFinal training set: {X_train.shape}")
print(f"Final test set: {X_test.shape}")
print(f"Class distribution (train): P300={np.sum(y_train==1)}, nP300={np.sum(y_train==0)}")
print(f"Class distribution (test): P300={np.sum(y_test==1)}, nP300={np.sum(y_test==0)}")

# Build the MLP model
print("\n" + "="*70)
print("Building Multi-Layer Neural Network")
print("="*70)

model = Sequential([
    Dense(256, activation='relu', input_shape=(X_train.shape[1],), name='hidden1'),
    Dropout(0.3),
    Dense(128, activation='relu', name='hidden2'),
    Dropout(0.3),
    Dense(64, activation='relu', name='hidden3'),
    Dense(2, activation='softmax', name='output')
])

model.compile(
    optimizer='adam',
    loss='categorical_crossentropy',
    metrics=['accuracy']
)

print("\nModel Architecture:")
model.summary()

# Train the model
print("\n" + "="*70)
print("Training the Model")
print("="*70)

history = model.fit(
    X_train, y_train_cat,
    epochs=50,
    batch_size=32,
    validation_split=0.15,
    verbose=1
)

# Evaluate the model
print("\n" + "="*70)
print("Model Evaluation")
print("="*70)

# Training accuracy
train_loss, train_acc = model.evaluate(X_train, y_train_cat, verbose=0)
print(f"\nTraining Accuracy: {train_acc*100:.2f}%")
print(f"Training Loss: {train_loss:.4f}")

# Test accuracy
test_loss, test_acc = model.evaluate(X_test, y_test_cat, verbose=0)
print(f"\nTest Accuracy: {test_acc*100:.2f}%")
print(f"Test Loss: {test_loss:.4f}")

# Predictions
y_pred = model.predict(X_test, verbose=0)
y_pred_classes = np.argmax(y_pred, axis=1)

# Detailed metrics
print("\n" + "="*70)
print("Classification Report")
print("="*70)
print(classification_report(y_test, y_pred_classes, 
                          target_names=['nP300 (0)', 'P300 (1)']))

# Confusion Matrix
cm = confusion_matrix(y_test, y_pred_classes)
print("\nConfusion Matrix:")
print(cm)

# Calculate metrics per class
tn, fp, fn, tp = cm.ravel()
sensitivity = tp / (tp + fn)  # Recall for P300
specificity = tn / (tn + fp)  # Recall for nP300
precision_p300 = tp / (tp + fp)
f1_p300 = 2 * (precision_p300 * sensitivity) / (precision_p300 + sensitivity)

print(f"\nDetailed Metrics:")
print(f"  Sensitivity (P300 Recall): {sensitivity*100:.2f}%")
print(f"  Specificity (nP300 Recall): {specificity*100:.2f}%")
print(f"  Precision (P300): {precision_p300*100:.2f}%")
print(f"  F1-Score (P300): {f1_p300:.4f}")

# Visualization
print("\n" + "="*70)
print("Generating Visualizations")
print("="*70)

fig = plt.figure(figsize=(20, 12))

# Plot 1: Training history - Accuracy
ax1 = plt.subplot(3, 3, 1)
plt.plot(history.history['accuracy'], label='Training', linewidth=2)
plt.plot(history.history['val_accuracy'], label='Validation', linewidth=2)
plt.xlabel('Epoch')
plt.ylabel('Accuracy')
plt.title('Model Accuracy Over Epochs')
plt.legend()
plt.grid(True, alpha=0.3)

# Plot 2: Training history - Loss
ax2 = plt.subplot(3, 3, 2)
plt.plot(history.history['loss'], label='Training', linewidth=2)
plt.plot(history.history['val_loss'], label='Validation', linewidth=2)
plt.xlabel('Epoch')
plt.ylabel('Loss')
plt.title('Model Loss Over Epochs')
plt.legend()
plt.grid(True, alpha=0.3)

# Plot 3: Confusion Matrix
ax3 = plt.subplot(3, 3, 3)
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
            xticklabels=['nP300', 'P300'],
            yticklabels=['nP300', 'P300'])
plt.title('Confusion Matrix')
plt.ylabel('True Label')
plt.xlabel('Predicted Label')

# Plot 4: Normalized Confusion Matrix
ax4 = plt.subplot(3, 3, 4)
cm_normalized = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]
sns.heatmap(cm_normalized, annot=True, fmt='.2%', cmap='Blues',
            xticklabels=['nP300', 'P300'],
            yticklabels=['nP300', 'P300'])
plt.title('Normalized Confusion Matrix')
plt.ylabel('True Label')
plt.xlabel('Predicted Label')

# Plot 5: Prediction distribution
ax5 = plt.subplot(3, 3, 5)
p300_probs = y_pred[y_test == 1][:, 1]
np300_probs = y_pred[y_test == 0][:, 1]
plt.hist(p300_probs, bins=30, alpha=0.6, label='True P300', color='blue', edgecolor='black')
plt.hist(np300_probs, bins=30, alpha=0.6, label='True nP300', color='red', edgecolor='black')
plt.xlabel('Predicted P300 Probability')
plt.ylabel('Frequency')
plt.title('Prediction Probability Distribution')
plt.legend()
plt.grid(True, alpha=0.3)

# Plot 6: Class-wise accuracy
ax6 = plt.subplot(3, 3, 6)
class_accuracies = [specificity * 100, sensitivity * 100]
bars = plt.bar(['nP300', 'P300'], class_accuracies, 
               color=['red', 'blue'], alpha=0.7, edgecolor='black')
plt.ylabel('Accuracy (%)')
plt.title('Per-Class Accuracy')
plt.ylim([0, 100])
plt.grid(True, alpha=0.3, axis='y')
for bar in bars:
    height = bar.get_height()
    plt.text(bar.get_x() + bar.get_width()/2., height,
            f'{height:.1f}%', ha='center', va='bottom', fontsize=10)

# Plot 7: Performance metrics comparison
ax7 = plt.subplot(3, 3, 7)
metrics = ['Accuracy', 'Sensitivity', 'Specificity', 'Precision']
values = [test_acc * 100, sensitivity * 100, specificity * 100, precision_p300 * 100]
bars = plt.barh(metrics, values, color=['green', 'blue', 'red', 'orange'], 
                alpha=0.7, edgecolor='black')
plt.xlabel('Score (%)')
plt.title('Performance Metrics Summary')
plt.xlim([0, 100])
plt.grid(True, alpha=0.3, axis='x')
for i, (bar, val) in enumerate(zip(bars, values)):
    plt.text(val + 1, i, f'{val:.1f}%', va='center', fontsize=9)

# Plot 8: Learning curves (smoothed)
ax8 = plt.subplot(3, 3, 8)
window_size = 5
train_acc_smooth = pd.Series(history.history['accuracy']).rolling(window=window_size).mean()
val_acc_smooth = pd.Series(history.history['val_accuracy']).rolling(window=window_size).mean()
plt.plot(train_acc_smooth, label='Training (smoothed)', linewidth=2)
plt.plot(val_acc_smooth, label='Validation (smoothed)', linewidth=2)
plt.xlabel('Epoch')
plt.ylabel('Accuracy')
plt.title('Smoothed Learning Curves')
plt.legend()
plt.grid(True, alpha=0.3)

# Plot 9: Final metrics summary table
ax9 = plt.subplot(3, 3, 9)
ax9.axis('off')
summary_text = f"""
FINAL PERFORMANCE SUMMARY

Dataset Statistics:
  Training samples: {len(X_train)}
  Test samples: {len(X_test)}
  Features: {X_train.shape[1]}
  
Model Architecture:
  Hidden Layer 1: 256 neurons + Dropout(0.3)
  Hidden Layer 2: 128 neurons + Dropout(0.3)
  Hidden Layer 3: 64 neurons
  Output Layer: 2 neurons (Softmax)
  
Test Results:
  Overall Accuracy: {test_acc*100:.2f}%
  P300 Sensitivity: {sensitivity*100:.2f}%
  nP300 Specificity: {specificity*100:.2f}%
  P300 Precision: {precision_p300*100:.2f}%
  P300 F1-Score: {f1_p300:.4f}
  
Confusion Matrix:
  True Negatives: {tn}
  False Positives: {fp}
  False Negatives: {fn}
  True Positives: {tp}
"""
plt.text(0.1, 0.5, summary_text, fontsize=10, family='monospace',
         verticalalignment='center')
plt.title('Performance Summary', fontsize=12, fontweight='bold')

plt.tight_layout()
plt.savefig('/home/harshit/coding/LNMIIT/NNA/assignment2/task1_mlp_performance.png', 
            dpi=300, bbox_inches='tight')
print("\nSaved: task1_mlp_performance.png")

print("\n" + "="*70)
print("Task 1 Complete!")
print("="*70)

plt.show()
