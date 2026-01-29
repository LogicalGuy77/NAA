import os
import numpy as np
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Flatten
from tensorflow.keras.utils import to_categorical
from tensorflow.keras.preprocessing.image import load_img, img_to_array
from sklearn.model_selection import train_test_split

# Paths to image folders
P300_DIR = '/home/harshit/coding/NAA/AI_ML/tf_images/p300/'
NP300_DIR = '/home/harshit/coding/NAA/AI_ML/tf_images/np300/'
IMG_SIZE = (64, 64)  # You can adjust this based on your image size

# Load images and labels
def load_images_from_folder(folder, label, img_size):
    images = []
    labels = []
    for filename in os.listdir(folder):
        if filename.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp')):
            img_path = os.path.join(folder, filename)
            img = load_img(img_path, target_size=img_size, color_mode='rgb')
            img = img_to_array(img) / 255.0
            images.append(img)
            labels.append(label)
    return images, labels

# Load P300 and nP300 images
p300_images, p300_labels = load_images_from_folder(P300_DIR, 1, IMG_SIZE)
np300_images, np300_labels = load_images_from_folder(NP300_DIR, 0, IMG_SIZE)

# Combine and prepare data
X = np.array(p300_images + np300_images)
y = np.array(p300_labels + np300_labels)

# One-hot encode labels for 2 classes (P300, nP300)
y_cat = to_categorical(y, num_classes=2)

# Flatten images for MLP input
X_flat = X.reshape(X.shape[0], -1)

# Split into train and test sets
X_train, X_test, y_train, y_test = train_test_split(X_flat, y_cat, test_size=0.2, random_state=42, stratify=y)

# Build the model
model = Sequential([
    Dense(512, activation='relu', input_shape=(X_flat.shape[1],)),
    Dense(2, activation='softmax')  # 2 classes: P300 and nP300
])

model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])

# Train the model
model.fit(X_train, y_train, epochs=20, batch_size=32, validation_split=0.1)

# Evaluate the model
loss, acc = model.evaluate(X_test, y_test)
print(f'Test accuracy: {acc:.4f}')
