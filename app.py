import os
import numpy as np
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Dropout
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.callbacks import ModelCheckpoint

# Constants
IMG_SIZE = (224, 224)
BATCH_SIZE = 8
EPOCHS = 5
DATA_DIR = 'dataset'

# Data Augmentation and Normalization
datagen = ImageDataGenerator(rescale=1./255)

train_data = datagen.flow_from_directory(
    os.path.join(DATA_DIR, 'training'),
    target_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    class_mode='categorical'
)

test_data = datagen.flow_from_directory(
    os.path.join(DATA_DIR, 'testing'),
    target_size=IMG_SIZE,
    batch_size=1,
    class_mode='categorical',
    shuffle=False
)

# Build CNN Model
model = Sequential([
    Conv2D(32, (3, 3), activation='relu', input_shape=(224, 224, 3)),
    MaxPooling2D(2, 2),
    Conv2D(64, (3, 3), activation='relu'),
    MaxPooling2D(2, 2),
    Flatten(),
    Dense(128, activation='relu'),
    Dropout(0.5),
    Dense(4, activation='softmax')  # 4 classes: glioma, meningioma, pituitary, notumor
])

model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])

# Save model checkpoints
os.makedirs('models', exist_ok=True)
checkpoint = ModelCheckpoint('models/final_model.h5', monitor='loss', save_best_only=True)

# Train the model
model.fit(
    train_data,
    epochs=EPOCHS,
    callbacks=[checkpoint]
)

# Evaluate on test data
loss, acc = model.evaluate(test_data)
print(f"Test Accuracy: {acc * 100:.2f}%")

