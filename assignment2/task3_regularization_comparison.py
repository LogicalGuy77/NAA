"""
Task 3: Compare L1 (Lasso) and L2 (Ridge) Regularization
Implements Elastic Net concept by comparing:
1. No regularization (baseline)
2. L1 regularization alone
3. L2 regularization alone  
4. L1 + L2 together (Elastic Net)
"""

import os
os.environ['CUDA_VISIBLE_DEVICES'] = '-1'  # Force CPU usage

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense
from tensorflow.keras.utils import to_categorical
from tensorflow.keras.regularizers import l1, l2, l1_l2
from tensorflow.keras.callbacks import Callback

# Paths to CSV files
P300_TRAIN = '/home/harshit/coding/LNMIIT/NNA/AI_ML/tf_images/S1_p300_Train.csv'
NP300_TRAIN = '/home/harshit/coding/LNMIIT/NNA/AI_ML/tf_images/S1_np300_Train.csv'
P300_TEST = '/home/harshit/coding/LNMIIT/NNA/AI_ML/tf_images/S1_p300_Test.csv'
NP300_TEST = '/home/harshit/coding/LNMIIT/NNA/AI_ML/tf_images/S1_np300_Test.csv'

# Regularization strength
L1_LAMBDA = 0.0001
L2_LAMBDA = 0.0001

# Custom callback to track weights over epochs
class WeightTracker(Callback):
    def __init__(self):
        super().__init__()
        self.weight_history = []
        
    def on_epoch_end(self, epoch, logs=None):
        weights = [layer.get_weights()[0] for layer in self.model.layers 
                  if len(layer.get_weights()) > 0]
        self.weight_history.append(weights)

print("="*70)
print("Task 3: L1/L2 Regularization Comparison (Elastic Net)")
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

# Calculate sparsity
def calculate_sparsity(weights, threshold=1e-3):
    return np.sum(np.abs(weights) < threshold) / weights.size * 100

# ===== MODEL 1: NO REGULARIZATION (Baseline) =====
print("\n" + "="*70)
print("Training WITHOUT Regularization (Baseline)")
print("="*70)

tracker_none = WeightTracker()

model_none = Sequential([
    Dense(128, activation='relu', input_shape=(X_train.shape[1],), name='hidden1'),
    Dense(64, activation='relu', name='hidden2'),
    Dense(2, activation='softmax', name='output')
])

model_none.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])
history_none = model_none.fit(X_train, y_train_cat, epochs=30, batch_size=32,
                               validation_split=0.15, verbose=1, callbacks=[tracker_none])
loss_none, acc_none = model_none.evaluate(X_test, y_test_cat, verbose=0)
print(f'No Regularization Test Accuracy: {acc_none*100:.2f}%')

# ===== MODEL 2: L1 REGULARIZATION (Lasso) =====
print("\n" + "="*70)
print(f"Training with L1 Regularization (Lasso, λ={L1_LAMBDA})")
print("="*70)

tracker_l1 = WeightTracker()

model_l1 = Sequential([
    Dense(128, activation='relu', input_shape=(X_train.shape[1],),
          kernel_regularizer=l1(L1_LAMBDA), name='hidden1'),
    Dense(64, activation='relu', kernel_regularizer=l1(L1_LAMBDA), name='hidden2'),
    Dense(2, activation='softmax', name='output')
])

model_l1.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])
history_l1 = model_l1.fit(X_train, y_train_cat, epochs=30, batch_size=32,
                          validation_split=0.15, verbose=1, callbacks=[tracker_l1])
loss_l1, acc_l1 = model_l1.evaluate(X_test, y_test_cat, verbose=0)
print(f'L1 Regularization Test Accuracy: {acc_l1*100:.2f}%')

# ===== MODEL 3: L2 REGULARIZATION (Ridge) =====
print("\n" + "="*70)
print(f"Training with L2 Regularization (Ridge, λ={L2_LAMBDA})")
print("="*70)

tracker_l2 = WeightTracker()

model_l2 = Sequential([
    Dense(128, activation='relu', input_shape=(X_train.shape[1],),
          kernel_regularizer=l2(L2_LAMBDA), name='hidden1'),
    Dense(64, activation='relu', kernel_regularizer=l2(L2_LAMBDA), name='hidden2'),
    Dense(2, activation='softmax', name='output')
])

model_l2.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])
history_l2 = model_l2.fit(X_train, y_train_cat, epochs=30, batch_size=32,
                          validation_split=0.15, verbose=1, callbacks=[tracker_l2])
loss_l2, acc_l2 = model_l2.evaluate(X_test, y_test_cat, verbose=0)
print(f'L2 Regularization Test Accuracy: {acc_l2*100:.2f}%')

# ===== MODEL 4: L1 + L2 REGULARIZATION (Elastic Net) =====
print("\n" + "="*70)
print(f"Training with L1 + L2 Regularization (Elastic Net)")
print(f"L1 λ={L1_LAMBDA}, L2 λ={L2_LAMBDA}")
print("="*70)

tracker_elastic = WeightTracker()

model_elastic = Sequential([
    Dense(128, activation='relu', input_shape=(X_train.shape[1],),
          kernel_regularizer=l1_l2(l1=L1_LAMBDA, l2=L2_LAMBDA), name='hidden1'),
    Dense(64, activation='relu', kernel_regularizer=l1_l2(l1=L1_LAMBDA, l2=L2_LAMBDA), name='hidden2'),
    Dense(2, activation='softmax', name='output')
])

model_elastic.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])
history_elastic = model_elastic.fit(X_train, y_train_cat, epochs=30, batch_size=32,
                                    validation_split=0.15, verbose=1, callbacks=[tracker_elastic])
loss_elastic, acc_elastic = model_elastic.evaluate(X_test, y_test_cat, verbose=0)
print(f'Elastic Net Test Accuracy: {acc_elastic*100:.2f}%')

# ===== WEIGHT ANALYSIS =====
print("\n" + "="*70)
print("Weight Analysis")
print("="*70)

# Extract final weights (hidden layer 1)
weights_none = tracker_none.weight_history[-1][0]
weights_l1 = tracker_l1.weight_history[-1][0]
weights_l2 = tracker_l2.weight_history[-1][0]
weights_elastic = tracker_elastic.weight_history[-1][0]

# Calculate sparsity
sparsity_none = calculate_sparsity(weights_none)
sparsity_l1 = calculate_sparsity(weights_l1)
sparsity_l2 = calculate_sparsity(weights_l2)
sparsity_elastic = calculate_sparsity(weights_elastic)

print(f"\nSparsity (% of near-zero weights, threshold=0.001):")
print(f"  No Regularization: {sparsity_none:.2f}%")
print(f"  L1 (Lasso):        {sparsity_l1:.2f}%")
print(f"  L2 (Ridge):        {sparsity_l2:.2f}%")
print(f"  Elastic Net:       {sparsity_elastic:.2f}%")

# Weight statistics
print(f"\nWeight Statistics (Hidden Layer 1):")
for name, weights in [("No Reg", weights_none), ("L1", weights_l1),
                      ("L2", weights_l2), ("Elastic Net", weights_elastic)]:
    print(f"\n{name}:")
    print(f"  Mean: {np.mean(weights):.6f}")
    print(f"  Std:  {np.std(weights):.6f}")
    print(f"  L1 Norm: {np.sum(np.abs(weights)):.2f}")
    print(f"  L2 Norm: {np.sqrt(np.sum(weights**2)):.2f}")

# ===== VISUALIZATION =====
print("\nGenerating comparison plots...")

fig = plt.figure(figsize=(20, 16))

colors = ['gray', 'blue', 'green', 'orange']
labels = ['No Reg', 'L1\n(Lasso)', 'L2\n(Ridge)', 'Elastic\nNet']

# Plot 1: Training accuracy
ax1 = plt.subplot(4, 4, 1)
plt.plot(history_none.history['accuracy'], label='No Reg', color=colors[0], linewidth=2)
plt.plot(history_l1.history['accuracy'], label='L1', color=colors[1], linewidth=2)
plt.plot(history_l2.history['accuracy'], label='L2', color=colors[2], linewidth=2)
plt.plot(history_elastic.history['accuracy'], label='Elastic', color=colors[3], linewidth=2)
plt.xlabel('Epoch')
plt.ylabel('Accuracy')
plt.title('Training Accuracy Comparison')
plt.legend()
plt.grid(True, alpha=0.3)

# Plot 2: Training loss
ax2 = plt.subplot(4, 4, 2)
plt.plot(history_none.history['loss'], label='No Reg', color=colors[0], linewidth=2)
plt.plot(history_l1.history['loss'], label='L1', color=colors[1], linewidth=2)
plt.plot(history_l2.history['loss'], label='L2', color=colors[2], linewidth=2)
plt.plot(history_elastic.history['loss'], label='Elastic', color=colors[3], linewidth=2)
plt.xlabel('Epoch')
plt.ylabel('Loss')
plt.title('Training Loss Comparison')
plt.legend()
plt.grid(True, alpha=0.3)

# Plot 3: Validation accuracy
ax3 = plt.subplot(4, 4, 3)
plt.plot(history_none.history['val_accuracy'], label='No Reg', color=colors[0], linewidth=2)
plt.plot(history_l1.history['val_accuracy'], label='L1', color=colors[1], linewidth=2)
plt.plot(history_l2.history['val_accuracy'], label='L2', color=colors[2], linewidth=2)
plt.plot(history_elastic.history['val_accuracy'], label='Elastic', color=colors[3], linewidth=2)
plt.xlabel('Epoch')
plt.ylabel('Accuracy')
plt.title('Validation Accuracy Comparison')
plt.legend()
plt.grid(True, alpha=0.3)

# Plot 4: Test accuracy bar chart
ax4 = plt.subplot(4, 4, 4)
accuracies = [acc_none*100, acc_l1*100, acc_l2*100, acc_elastic*100]
bars = plt.bar(labels, accuracies, color=colors, alpha=0.7, edgecolor='black')
plt.ylabel('Test Accuracy (%)')
plt.title('Test Accuracy Comparison')
plt.ylim([0, 100])
plt.grid(True, alpha=0.3, axis='y')
for bar, val in zip(bars, accuracies):
    plt.text(bar.get_x() + bar.get_width()/2., val + 1, f'{val:.1f}%',
            ha='center', va='bottom', fontsize=9)

# Plot 5: Sparsity comparison
ax5 = plt.subplot(4, 4, 5)
sparsities = [sparsity_none, sparsity_l1, sparsity_l2, sparsity_elastic]
bars = plt.bar(labels, sparsities, color=colors, alpha=0.7, edgecolor='black')
plt.ylabel('Sparsity (%)')
plt.title('Weight Sparsity Comparison')
plt.grid(True, alpha=0.3, axis='y')
for bar, val in zip(bars, sparsities):
    plt.text(bar.get_x() + bar.get_width()/2., val + 1, f'{val:.1f}%',
            ha='center', va='bottom', fontsize=9)

# Plot 6-9: Weight distributions
for idx, (weights, color, label) in enumerate([(weights_none, colors[0], 'No Regularization'),
                                                 (weights_l1, colors[1], 'L1 (Lasso)'),
                                                 (weights_l2, colors[2], 'L2 (Ridge)'),
                                                 (weights_elastic, colors[3], 'Elastic Net')]):
    ax = plt.subplot(4, 4, 6 + idx)
    plt.hist(weights.flatten(), bins=50, alpha=0.7, color=color, edgecolor='black')
    plt.xlabel('Weight Value')
    plt.ylabel('Frequency')
    plt.title(f'{label}\nMean: {np.mean(weights):.4f}, Std: {np.std(weights):.4f}')
    plt.grid(True, alpha=0.3)

# Plot 10: Overlapped distributions
ax10 = plt.subplot(4, 4, 10)
plt.hist(weights_none.flatten(), bins=50, alpha=0.4, color=colors[0], label='No Reg')
plt.hist(weights_l1.flatten(), bins=50, alpha=0.4, color=colors[1], label='L1')
plt.hist(weights_l2.flatten(), bins=50, alpha=0.4, color=colors[2], label='L2')
plt.hist(weights_elastic.flatten(), bins=50, alpha=0.4, color=colors[3], label='Elastic')
plt.xlabel('Weight Value')
plt.ylabel('Frequency')
plt.title('Overlapped Weight Distributions')
plt.legend(fontsize=8)
plt.grid(True, alpha=0.3)

# Plot 11: Box plot
ax11 = plt.subplot(4, 4, 11)
data = [weights_none.flatten(), weights_l1.flatten(), 
        weights_l2.flatten(), weights_elastic.flatten()]
bp = plt.boxplot(data, tick_labels=labels, showfliers=False, patch_artist=True)
for patch, color in zip(bp['boxes'], colors):
    patch.set_facecolor(color)
    patch.set_alpha(0.7)
plt.ylabel('Weight Value')
plt.title('Weight Distribution Box Plot')
plt.grid(True, alpha=0.3, axis='y')

# Plot 12: L1 norm evolution
ax12 = plt.subplot(4, 4, 12)
l1_norms_none = [np.sum(np.abs(w[0])) for w in tracker_none.weight_history]
l1_norms_l1 = [np.sum(np.abs(w[0])) for w in tracker_l1.weight_history]
l1_norms_l2 = [np.sum(np.abs(w[0])) for w in tracker_l2.weight_history]
l1_norms_elastic = [np.sum(np.abs(w[0])) for w in tracker_elastic.weight_history]
plt.plot(l1_norms_none, label='No Reg', color=colors[0], linewidth=2)
plt.plot(l1_norms_l1, label='L1', color=colors[1], linewidth=2)
plt.plot(l1_norms_l2, label='L2', color=colors[2], linewidth=2)
plt.plot(l1_norms_elastic, label='Elastic', color=colors[3], linewidth=2)
plt.xlabel('Epoch')
plt.ylabel('L1 Norm')
plt.title('L1 Norm Evolution (Hidden Layer 1)')
plt.legend()
plt.grid(True, alpha=0.3)

# Plot 13: L2 norm evolution
ax13 = plt.subplot(4, 4, 13)
l2_norms_none = [np.sqrt(np.sum(w[0]**2)) for w in tracker_none.weight_history]
l2_norms_l1 = [np.sqrt(np.sum(w[0]**2)) for w in tracker_l1.weight_history]
l2_norms_l2 = [np.sqrt(np.sum(w[0]**2)) for w in tracker_l2.weight_history]
l2_norms_elastic = [np.sqrt(np.sum(w[0]**2)) for w in tracker_elastic.weight_history]
plt.plot(l2_norms_none, label='No Reg', color=colors[0], linewidth=2)
plt.plot(l2_norms_l1, label='L1', color=colors[1], linewidth=2)
plt.plot(l2_norms_l2, label='L2', color=colors[2], linewidth=2)
plt.plot(l2_norms_elastic, label='Elastic', color=colors[3], linewidth=2)
plt.xlabel('Epoch')
plt.ylabel('L2 Norm')
plt.title('L2 Norm Evolution (Hidden Layer 1)')
plt.legend()
plt.grid(True, alpha=0.3)

# Plot 14: Weight magnitude comparison
ax14 = plt.subplot(4, 4, 14)
mag_none = np.mean(np.abs(weights_none))
mag_l1 = np.mean(np.abs(weights_l1))
mag_l2 = np.mean(np.abs(weights_l2))
mag_elastic = np.mean(np.abs(weights_elastic))
bars = plt.bar(labels, [mag_none, mag_l1, mag_l2, mag_elastic],
               color=colors, alpha=0.7, edgecolor='black')
plt.ylabel('Mean Absolute Weight')
plt.title('Mean Weight Magnitude Comparison')
plt.grid(True, alpha=0.3, axis='y')
for bar in bars:
    height = bar.get_height()
    plt.text(bar.get_x() + bar.get_width()/2., height,
            f'{height:.4f}', ha='center', va='bottom', fontsize=9)

# Plot 15: Statistics summary
ax15 = plt.subplot(4, 4, 15)
ax15.axis('off')
summary = f"""
WEIGHT STATISTICS SUMMARY

Sparsity (threshold=0.001):
  No Reg:     {sparsity_none:.2f}%
  L1 (Lasso): {sparsity_l1:.2f}%
  L2 (Ridge): {sparsity_l2:.2f}%
  Elastic:    {sparsity_elastic:.2f}%

Test Accuracy:
  No Reg:     {acc_none*100:.2f}%
  L1 (Lasso): {acc_l1*100:.2f}%
  L2 (Ridge): {acc_l2*100:.2f}%
  Elastic:    {acc_elastic*100:.2f}%

Regularization:
  L1 λ = {L1_LAMBDA}
  L2 λ = {L2_LAMBDA}
"""
plt.text(0.1, 0.5, summary, fontsize=10, family='monospace', verticalalignment='center')
plt.title('Summary Statistics', fontsize=11, fontweight='bold')

# Plot 16: Key insights
ax16 = plt.subplot(4, 4, 16)
ax16.axis('off')
insights = f"""
KEY INSIGHTS

Regularization Effects:
  • L1: Promotes sparsity
    ({sparsity_l1:.1f}% sparse weights)
  
  • L2: Reduces magnitudes
    (Mean: {mag_l2:.4f})
  
  • Elastic Net: Combined
    ({sparsity_elastic:.1f}% sparse)

Best Performance:
  Accuracy: {"No Reg" if acc_none == max(acc_none, acc_l1, acc_l2, acc_elastic) else "L1" if acc_l1 == max(acc_none, acc_l1, acc_l2, acc_elastic) else "L2" if acc_l2 == max(acc_none, acc_l1, acc_l2, acc_elastic) else "Elastic"} ({max(acc_none, acc_l1, acc_l2, acc_elastic)*100:.2f}%)
  
Trade-off:
  Higher sparsity may reduce
  model capacity & accuracy
"""
plt.text(0.1, 0.5, insights, fontsize=9, family='monospace', verticalalignment='center')
plt.title('Key Insights', fontsize=11, fontweight='bold')

plt.tight_layout()
plt.savefig('/home/harshit/coding/LNMIIT/NNA/assignment2/task3_regularization_comparison.png',
            dpi=300, bbox_inches='tight')
print("Saved: task3_regularization_comparison.png")

print("\n" + "="*70)
print("SUMMARY REPORT")
print("="*70)
print(f"\nRegularization Parameters: L1 λ={L1_LAMBDA}, L2 λ={L2_LAMBDA}")
print(f"\nTest Accuracy:")
print(f"  No Regularization: {acc_none*100:.2f}%")
print(f"  L1 (Lasso):        {acc_l1*100:.2f}%")
print(f"  L2 (Ridge):        {acc_l2*100:.2f}%")
print(f"  Elastic Net:       {acc_elastic*100:.2f}%")

print(f"\nSparsity:")
print(f"  No Regularization: {sparsity_none:.2f}%")
print(f"  L1 (Lasso):        {sparsity_l1:.2f}%")
print(f"  L2 (Ridge):        {sparsity_l2:.2f}%")
print(f"  Elastic Net:       {sparsity_elastic:.2f}%")

print("\n" + "="*70)
print("Task 3 Complete!")
print("="*70)

plt.show()
