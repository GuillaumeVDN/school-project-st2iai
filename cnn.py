# Importing libraries
from keras.models import Sequential
from keras.layers import Conv2D, MaxPooling2D, Flatten, Dense
from keras.preprocessing.image import ImageDataGenerator
from keras.preprocessing import image
import numpy as np


# Initialising the CNN
print("Initializing the CNN...")
classifier = Sequential()

# Step 1 - Convolution
print("Step 1 - Convolution...")
classifier.add(Conv2D(32, (3, 3), input_shape=(64, 64, 3), activation="relu"))

# Step 2 - Pooling
print("Step 2 - Pooling...")
classifier.add(MaxPooling2D(pool_size=(2, 2)))

# Adding a second convolutional layer
print("Adding a second convolutional layer...")
classifier.add(Conv2D(32, (3, 3), activation="relu"))
classifier.add(MaxPooling2D(pool_size=(2, 2)))

# Step 3 - Flattening
print("Step 3 - Flattening...")
classifier.add(Flatten())

# Step 4 - Full connection
print("Step 4 - Full connection...")
classifier.add(Dense(units=128, activation="relu"))
classifier.add(Dense(units=1, activation="sigmoid"))

# Compiling the CNN
print("Compiling the CNN...")
classifier.compile(optimizer="adam", loss="binary_crossentropy", metrics=["accuracy"])

# Part 2 - Fitting the CNN to the images
print("Fitting the CNN to the images...")
train_datagen = ImageDataGenerator(
    rescale=1.0 / 255, shear_range=0.2, zoom_range=0.2, horizontal_flip=True
)

test_datagen = ImageDataGenerator(rescale=1.0 / 255)

training_set = train_datagen.flow_from_directory(
    "archive/dataset/training_set",
    target_size=(64, 64),
    batch_size=32,
    class_mode="binary",
)

test_set = test_datagen.flow_from_directory(
    "archive/dataset/test_set", target_size=(64, 64), batch_size=32, class_mode="binary"
)

# Use Model.fit instead of Model.fit_generator
classifier.fit(
    training_set,
    steps_per_epoch=len(training_set),
    epochs=25,
    validation_data=test_set,
    validation_steps=len(test_set),
)

# Saving the model
print("Saving the model...")
classifier.save("my_model.h5")
print("Model saved successfully!")
