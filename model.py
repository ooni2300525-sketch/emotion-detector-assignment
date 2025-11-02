import tensorflow as tf
import tensorflow_datasets as tfds
from tensorflow import keras
from tensorflow.keras import layers
import numpy as np
import os

# Load FER2013 dataset
def load_fer2013():
    ds_train, ds_test = tfds.load('fer2013', split=['train', 'test'], shuffle_files=True, as_supervised=True)
    def preprocess(image, label):
        image = tf.cast(image, tf.float32) / 255.0
        image = tf.image.resize(image, (48, 48))
        return image, label
    ds_train = ds_train.map(preprocess).batch(32).prefetch(tf.data.AUTOTUNE)
    ds_test = ds_test.map(preprocess).batch(32).prefetch(tf.data.AUTOTUNE)
    return ds_train, ds_test

# Build simple CNN model
def build_model(num_classes=7):
    model = keras.Sequential([
        layers.Conv2D(32, (3, 3), activation='relu', input_shape=(48, 48, 1)),
        layers.MaxPooling2D((2, 2)),
        layers.Conv2D(64, (3, 3), activation='relu'),
        layers.MaxPooling2D((2, 2)),
        layers.Conv2D(64, (3, 3), activation='relu'),
        layers.Flatten(),
        layers.Dense(64, activation='relu'),
        layers.Dense(num_classes, activation='softmax')
    ])
    model.compile(optimizer='adam', loss='sparse_categorical_crossentropy', metrics=['accuracy'])
    return model

if __name__ == "__main__":
    # Grayscale conversion for FER2013
    ds_train, ds_test = load_fer2013()
    
    # Build and train
    model = build_model()
    model.fit(ds_train, epochs=10, validation_data=ds_test)
    
    # Save model
    model.save('emotion_model.h5')
    print("Model saved as emotion_model.h5")