"""
Task 2: Compare Stochastic Gradient Descent vs Batch Gradient Descent
Extract and compare weights after 5th epoch
"""

import os
os.environ['CUDA_VISIBLE_DEVICES'] = '-1'  # Force CPU usage

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense
from tensorflow.keras.utils import to_categorical
from tensorflow.keras.callbacks import Callback

# Paths to CSV files
P300_TRAIN = '/home/harshit/coding/LNMIIT/NNA/AI_ML/tf_images/S1_p300_Train.csv'
NP300_TRAIN = '/home/harshit/coding/LNMIIT/NNA/AI_ML/tf_images/S1_np300_Train.csv'
P300_TEST = '/home/harshit/coding/LNMIIT/NNA/AI_ML/tf_images/S1_p300_Test.csv'
NP300_TEST = '/home/harshit/coding/LNMIIT/NNA/AI_ML/tf_images/S1_np300_Test.csv'

# Custom callback to capture weights after 5th epoch
class WeightCapture(Callback):
    def __init__(self):
        super().__init__()
        self.weights_epoch_5 = None
        
    def on_epoch_end(self, epoch, logs=None):
        if epoch == 4:  # 0-indexed, so epoch 4 is the 5th epoch
            self.weights_epoch_5 = [layer.get_weights() for layer in self.model.layers 
                                   if len(layer.get_weights()) > 0]

print("="*70)
print("Task 2: SGD vs Batch Gradient Descent Comparison")
print("="*70)

# Load and prepare data
print("\nLoading data...")
p300_train = pd.read_csv(P300_TRAIN, header=None).values
np300_train = pd.read_csv(NP300_TRAIN, header=None).values
p300_test = pd.read_csv(P300_TEST, header=None).values
np300_test = pd.read_csv(NP300_TEST, header=None).values

X_train = np.vstack([p300_train, np300_train])
y_train = np.hstack([np.ones(len(p300_train)), np.zeros(len(np300_train))])
X_test = np.vstack([p300_test, np300_test])
y_test = np.hstack([np.ones(len(p300_test)), np.zeros(len(np300_test))])

# Shuffle
shuffle_idx = np.random.permutation(len(X_train))
X_train = X_train[shuffle_idx]
y_train = y_train[shuffle_idx]

# Normalize
mean = X_train.mean(axis=0)
std = X_train.std(axis=0)
std[std == 0] = 1
X_train = (X_train - mean) / std
X_test = (X_test - mean) / std

# One-hot encode
y_train_cat = to_categorical(y_train, num_classes=2)
y_test_cat = to_categorical(y_test, num_classes=2)

print(f"Training samples: {X_train.shape[0]}")
print(f"Test samples: {X_test.shape[0]}")
print(f"Features: {X_train.shape[1]}")

# ===== MODEL 1: STOCHASTIC GRADIENT DESCENT (batch_size=1) =====
print("\n" + "="*70)
print("Training with Stochastic Gradient Descent (batch_size=1)")
print("="*70)

sgd_callback = WeightCapture()

model_sgd = Sequential([
    Dense(128, activation='relu', input_shape=(X_train.shape[1],), name='hidden1'),
    Dense(64, activation='relu', name='hidden2'),
    Dense(2, activation='softmax', name='output')
])

model_sgd.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])

history_sgd = model_sgd.fit(
    X_train, y_train_cat,
    epochs=10,
    batch_size=1,  # SGD: 1 sample at a time
    validation_split=0.15,
    verbose=1,
    callbacks=[sgd_callback]
)

loss_sgd, acc_sgd = model_sgd.evaluate(X_test, y_test_cat, verbose=0)
print(f'\nSGD Test Accuracy: {acc_sgd*100:.2f}%')

# ===== MODEL 2: BATCH GRADIENT DESCENT (full batch) =====
print("\n" + "="*70)
print("Training with Batch Gradient Descent (full batch)")
print("="*70)

batch_callback = WeightCapture()

model_batch = Sequential([
    Dense(128, activation='relu', input_shape=(X_train.shape[1],), name='hidden1'),
    Dense(64, activation='relu', name='hidden2'),
    Dense(2, activation='softmax', name='output')
])

model_batch.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])

# Use entire training set as batch size
batch_size = len(X_train)

history_batch = model_batch.fit(
    X_train, y_train_cat,
    epochs=10,
    batch_size=batch_size,  # Batch GD: entire dataset
    validation_split=0.15,
    verbose=1,
    callbacks=[batch_callback]
)

loss_batch, acc_batch = model_batch.evaluate(X_test, y_test_cat, verbose=0)
print(f'\nBatch GD Test Accuracy: {acc_batch*100:.2f}%')

# ===== WEIGHT EXTRACTION AND COMPARISON =====
print("\n" + "="*70)
print("Weight Analysis After 5th Epoch")
print("="*70)

# Extract weights between hidden1 and hidden2 (ht to ht+1)
sgd_weights_h1_to_h2 = sgd_callback.weights_epoch_5[1][0]  # hidden2 weights
batch_weights_h1_to_h2 = batch_callback.weights_epoch_5[1][0]

print(f"\nWeight matrix shape (Hidden1 to Hidden2): {sgd_weights_h1_to_h2.shape}")
print(f"SGD weights - Mean: {np.mean(sgd_weights_h1_to_h2):.6f}, Std: {np.std(sgd_weights_h1_to_h2):.6f}")
print(f"Batch GD weights - Mean: {np.mean(batch_weights_h1_to_h2):.6f}, Std: {np.std(batch_weights_h1_to_h2):.6f}")

# Also extract weights from hidden2 to output
sgd_weights_h2_to_out = sgd_callback.weights_epoch_5[2][0]
batch_weights_h2_to_out = batch_callback.weights_epoch_5[2][0]

print(f"\nWeight matrix shape (Hidden2 to Output): {sgd_weights_h2_to_out.shape}")
print(f"SGD weights - Mean: {np.mean(sgd_weights_h2_to_out):.6f}, Std: {np.std(sgd_weights_h2_to_out):.6f}")
print(f"Batch GD weights - Mean: {np.mean(batch_weights_h2_to_out):.6f}, Std: {np.std(batch_weights_h2_to_out):.6f}")

# ===== VISUALIZATION =====
print("\nGenerating comparison plots...")

fig = plt.figure(figsize=(20, 14))

# Plot 1: Training accuracy comparison
ax1 = plt.subplot(4, 4, 1)
plt.plot(history_sgd.history['accuracy'], label='SGD Training', marker='o', markersize=4)
plt.plot(history_batch.history['accuracy'], label='Batch GD Training', marker='s', markersize=4)
plt.axvline(x=4, color='r', linestyle='--', alpha=0.5, label='5th Epoch')
plt.xlabel('Epoch')
plt.ylabel('Accuracy')
plt.title('Training Accuracy: SGD vs Batch GD')
plt.legend()
plt.grid(True, alpha=0.3)

# Plot 2: Training loss comparison
ax2 = plt.subplot(4, 4, 2)
plt.plot(history_sgd.history['loss'], label='SGD Training', marker='o', markersize=4)
plt.plot(history_batch.history['loss'], label='Batch GD Training', marker='s', markersize=4)
plt.axvline(x=4, color='r', linestyle='--', alpha=0.5, label='5th Epoch')
plt.xlabel('Epoch')
plt.ylabel('Loss')
plt.title('Training Loss: SGD vs Batch GD')
plt.legend()
plt.grid(True, alpha=0.3)

# Plot 3: Validation accuracy comparison
ax3 = plt.subplot(4, 4, 3)
plt.plot(history_sgd.history['val_accuracy'], label='SGD Validation', marker='o', markersize=4)
plt.plot(history_batch.history['val_accuracy'], label='Batch GD Validation', marker='s', markersize=4)
plt.axvline(x=4, color='r', linestyle='--', alpha=0.5, label='5th Epoch')
plt.xlabel('Epoch')
plt.ylabel('Accuracy')
plt.title('Validation Accuracy: SGD vs Batch GD')
plt.legend()
plt.grid(True, alpha=0.3)

# Plot 4: Test accuracy bar chart
ax4 = plt.subplot(4, 4, 4)
bars = plt.bar(['SGD', 'Batch GD'], [acc_sgd*100, acc_batch*100], 
               color=['blue', 'green'], alpha=0.7, edgecolor='black')
plt.ylabel('Test Accuracy (%)')
plt.title('Final Test Accuracy Comparison')
plt.ylim([0, 100])
plt.grid(True, alpha=0.3, axis='y')
for bar in bars:
    height = bar.get_height()
    plt.text(bar.get_x() + bar.get_width()/2., height,
            f'{height:.1f}%', ha='center', va='bottom')

# Plot 5: Weight distribution - SGD (Hidden1 to Hidden2)
ax5 = plt.subplot(4, 4, 5)
plt.hist(sgd_weights_h1_to_h2.flatten(), bins=50, alpha=0.7, color='blue', edgecolor='black')
plt.xlabel('Weight Value')
plt.ylabel('Frequency')
plt.title(f'SGD Weights (H1→H2, Epoch 5)\nMean: {np.mean(sgd_weights_h1_to_h2):.4f}')
plt.grid(True, alpha=0.3)

# Plot 6: Weight distribution - Batch GD (Hidden1 to Hidden2)
ax6 = plt.subplot(4, 4, 6)
plt.hist(batch_weights_h1_to_h2.flatten(), bins=50, alpha=0.7, color='green', edgecolor='black')
plt.xlabel('Weight Value')
plt.ylabel('Frequency')
plt.title(f'Batch GD Weights (H1→H2, Epoch 5)\nMean: {np.mean(batch_weights_h1_to_h2):.4f}')
plt.grid(True, alpha=0.3)

# Plot 7: Overlapped distributions (H1 to H2)
ax7 = plt.subplot(4, 4, 7)
plt.hist(sgd_weights_h1_to_h2.flatten(), bins=50, alpha=0.5, color='blue', 
         label='SGD', edgecolor='black')
plt.hist(batch_weights_h1_to_h2.flatten(), bins=50, alpha=0.5, color='green', 
         label='Batch GD', edgecolor='black')
plt.xlabel('Weight Value')
plt.ylabel('Frequency')
plt.title('Overlapped Weight Distributions (H1→H2)')
plt.legend()
plt.grid(True, alpha=0.3)

# Plot 8: Weight difference heatmap (H1 to H2, sample)
ax8 = plt.subplot(4, 4, 8)
weight_diff_h1h2 = sgd_weights_h1_to_h2 - batch_weights_h1_to_h2
sample_size = min(64, sgd_weights_h1_to_h2.shape[0])
im = plt.imshow(weight_diff_h1h2[:sample_size, :].T, aspect='auto', 
                cmap='RdBu_r', interpolation='nearest')
plt.colorbar(im, label='Weight Difference')
plt.xlabel('Hidden1 Neuron Index')
plt.ylabel('Hidden2 Neuron')
plt.title(f'Weight Difference (SGD - Batch)\nH1→H2 (first {sample_size} neurons)')

# Plot 9: Weight distribution - SGD (Hidden2 to Output)
ax9 = plt.subplot(4, 4, 9)
plt.hist(sgd_weights_h2_to_out.flatten(), bins=30, alpha=0.7, color='blue', edgecolor='black')
plt.xlabel('Weight Value')
plt.ylabel('Frequency')
plt.title(f'SGD Weights (H2→Out, Epoch 5)\nMean: {np.mean(sgd_weights_h2_to_out):.4f}')
plt.grid(True, alpha=0.3)

# Plot 10: Weight distribution - Batch GD (Hidden2 to Output)
ax10 = plt.subplot(4, 4, 10)
plt.hist(batch_weights_h2_to_out.flatten(), bins=30, alpha=0.7, color='green', edgecolor='black')
plt.xlabel('Weight Value')
plt.ylabel('Frequency')
plt.title(f'Batch GD Weights (H2→Out, Epoch 5)\nMean: {np.mean(batch_weights_h2_to_out):.4f}')
plt.grid(True, alpha=0.3)

# Plot 11: Box plot comparison (H1 to H2)
ax11 = plt.subplot(4, 4, 11)
data = [sgd_weights_h1_to_h2.flatten(), batch_weights_h1_to_h2.flatten()]
bp = plt.boxplot(data, tick_labels=['SGD', 'Batch GD'], showfliers=False, patch_artist=True)
bp['boxes'][0].set_facecolor('blue')
bp['boxes'][1].set_facecolor('green')
for patch in bp['boxes']:
    patch.set_alpha(0.7)
plt.ylabel('Weight Value')
plt.title('Weight Distribution Comparison (H1→H2)')
plt.grid(True, alpha=0.3, axis='y')

# Plot 12: Box plot comparison (H2 to Output)
ax12 = plt.subplot(4, 4, 12)
data2 = [sgd_weights_h2_to_out.flatten(), batch_weights_h2_to_out.flatten()]
bp2 = plt.boxplot(data2, tick_labels=['SGD', 'Batch GD'], showfliers=False, patch_artist=True)
bp2['boxes'][0].set_facecolor('blue')
bp2['boxes'][1].set_facecolor('green')
for patch in bp2['boxes']:
    patch.set_alpha(0.7)
plt.ylabel('Weight Value')
plt.title('Weight Distribution Comparison (H2→Out)')
plt.grid(True, alpha=0.3, axis='y')

# Plot 13: Weight magnitude comparison
ax13 = plt.subplot(4, 4, 13)
sgd_mags = np.abs(sgd_weights_h1_to_h2).flatten()
batch_mags = np.abs(batch_weights_h1_to_h2).flatten()
sample_indices = np.random.choice(len(sgd_mags), size=min(1000, len(sgd_mags)), replace=False)
plt.scatter(sgd_mags[sample_indices], batch_mags[sample_indices], alpha=0.3, s=5)
max_val = max(sgd_mags.max(), batch_mags.max())
plt.plot([0, max_val], [0, max_val], 'r--', label='y=x')
plt.xlabel('SGD Weight Magnitude')
plt.ylabel('Batch GD Weight Magnitude')
plt.title('Weight Magnitude Comparison (H1→H2)')
plt.legend()
plt.grid(True, alpha=0.3)

# Plot 14: Correlation analysis
ax14 = plt.subplot(4, 4, 14)
corr_h1h2 = np.corrcoef(sgd_weights_h1_to_h2.flatten(), batch_weights_h1_to_h2.flatten())[0, 1]
corr_h2out = np.corrcoef(sgd_weights_h2_to_out.flatten(), batch_weights_h2_to_out.flatten())[0, 1]
bars = plt.bar(['H1→H2', 'H2→Out'], [corr_h1h2, corr_h2out], 
               color=['purple', 'orange'], alpha=0.7, edgecolor='black')
plt.ylabel('Correlation Coefficient')
plt.title('Weight Correlation: SGD vs Batch GD')
plt.ylim([-1, 1])
plt.axhline(y=0, color='black', linestyle='-', linewidth=0.5)
plt.grid(True, alpha=0.3, axis='y')
for bar in bars:
    height = bar.get_height()
    plt.text(bar.get_x() + bar.get_width()/2., height,
            f'{height:.3f}', ha='center', va='bottom' if height > 0 else 'top')

# Plot 15: Statistics summary
ax15 = plt.subplot(4, 4, 15)
ax15.axis('off')
summary = f"""
WEIGHT STATISTICS (Epoch 5)

Hidden1 → Hidden2 ({sgd_weights_h1_to_h2.shape}):
  SGD:
    Mean: {np.mean(sgd_weights_h1_to_h2):.6f}
    Std:  {np.std(sgd_weights_h1_to_h2):.6f}
    Min:  {np.min(sgd_weights_h1_to_h2):.6f}
    Max:  {np.max(sgd_weights_h1_to_h2):.6f}
  
  Batch GD:
    Mean: {np.mean(batch_weights_h1_to_h2):.6f}
    Std:  {np.std(batch_weights_h1_to_h2):.6f}
    Min:  {np.min(batch_weights_h1_to_h2):.6f}
    Max:  {np.max(batch_weights_h1_to_h2):.6f}
  
  Correlation: {corr_h1h2:.4f}
  Mean Abs Diff: {np.mean(np.abs(weight_diff_h1h2)):.6f}
"""
plt.text(0.1, 0.5, summary, fontsize=9, family='monospace', verticalalignment='center')
plt.title('Weight Statistics Summary', fontsize=11, fontweight='bold')

# Plot 16: Performance summary
ax16 = plt.subplot(4, 4, 16)
ax16.axis('off')
perf_summary = f"""
PERFORMANCE SUMMARY

Test Accuracy:
  SGD:      {acc_sgd*100:.2f}%
  Batch GD: {acc_batch*100:.2f}%

Training Configuration:
  Architecture: 128→64→2
  Epochs: 10
  SGD batch size: 1
  Batch GD batch size: {batch_size}
  
Dataset:
  Training: {len(X_train)} samples
  Test: {len(X_test)} samples
  Features: {X_train.shape[1]}
"""
plt.text(0.1, 0.5, perf_summary, fontsize=9, family='monospace', verticalalignment='center')
plt.title('Performance Summary', fontsize=11, fontweight='bold')

plt.tight_layout()
plt.savefig('/home/harshit/coding/LNMIIT/NNA/assignment2/task2_sgd_vs_batch_comparison.png',
            dpi=300, bbox_inches='tight')
print("Saved: task2_sgd_vs_batch_comparison.png")

print("\n" + "="*70)
print("Detailed Weight Statistics (Epoch 5)")
print("="*70)

print(f"\nHidden1 → Hidden2 Weights:")
print(f"  SGD:      Mean={np.mean(sgd_weights_h1_to_h2):.6f}, Std={np.std(sgd_weights_h1_to_h2):.6f}")
print(f"  Batch GD: Mean={np.mean(batch_weights_h1_to_h2):.6f}, Std={np.std(batch_weights_h1_to_h2):.6f}")
print(f"  Correlation: {corr_h1h2:.6f}")
print(f"  Mean Absolute Difference: {np.mean(np.abs(weight_diff_h1h2)):.6f}")

print(f"\nHidden2 → Output Weights:")
print(f"  SGD:      Mean={np.mean(sgd_weights_h2_to_out):.6f}, Std={np.std(sgd_weights_h2_to_out):.6f}")
print(f"  Batch GD: Mean={np.mean(batch_weights_h2_to_out):.6f}, Std={np.std(batch_weights_h2_to_out):.6f}")
print(f"  Correlation: {corr_h2out:.6f}")

print("\n" + "="*70)
print("Task 2 Complete!")
print("="*70)

plt.show()
