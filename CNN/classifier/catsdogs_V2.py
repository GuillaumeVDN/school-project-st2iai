# # the data, shuffled and split between train and test sets
# (X_train, Y_train), (X_test, Y_test) = mnist.load_data()

# print("X_train shape:", X_train.shape)
# print("Y_train shape:", Y_train.shape)
# print("X_test shape:", X_test.shape)
# print("Y_test shape:", Y_test.shape)

# # Console output:
# # X_train shape: (60000, 28, 28)
# # Y_train shape: (60000,)
# # X_test shape: (10000, 28, 28)
# # Y_test shape: (10000,)

# Importing libraries
from keras.models import Sequential
from keras.layers import (
    Conv2D,
    Flatten,
    Dense,
    BatchNormalization,
    Dropout,
)
from keras.preprocessing.image import ImageDataGenerator


classifier = Sequential()
classifier.add(Conv2D(32, kernel_size=3, activation="relu", input_shape=(64, 64, 3)))
classifier.add(BatchNormalization())
classifier.add(Conv2D(32, kernel_size=3, activation="relu"))
classifier.add(BatchNormalization())
classifier.add(Conv2D(32, kernel_size=5, strides=2, padding="same", activation="relu"))
classifier.add(BatchNormalization())
classifier.add(Dropout(0.4))

classifier.add(Conv2D(64, kernel_size=3, activation="relu"))
classifier.add(BatchNormalization())
classifier.add(Conv2D(64, kernel_size=3, activation="relu"))
classifier.add(BatchNormalization())
classifier.add(Conv2D(64, kernel_size=5, strides=2, padding="same", activation="relu"))
classifier.add(BatchNormalization())
classifier.add(Dropout(0.4))

classifier.add(Conv2D(128, kernel_size=4, activation="relu"))
classifier.add(BatchNormalization())

classifier.add(Flatten())

classifier.add(Dropout(0.4))
classifier.add(Dense(2, activation="softmax"))

classifier.compile(optimizer="adam", loss="binary_crossentropy", metrics=["accuracy"])

# Fitting the CNN to the images
print("Fitting the CNN to the images...")
train_datagen = ImageDataGenerator(
    rescale=1.0 / 255, shear_range=0.2, zoom_range=0.2, horizontal_flip=True
)

test_datagen = ImageDataGenerator(rescale=1.0 / 255)

training_set = train_datagen.flow_from_directory(
    "archive/dataset/training_set",
    target_size=(64, 64),
    batch_size=32,
    class_mode="categorical",
)

test_set = test_datagen.flow_from_directory(
    "archive/dataset/test_set",
    target_size=(64, 64),
    batch_size=32,
    class_mode="categorical",
)

classifier.fit(
    training_set,
    steps_per_epoch=len(training_set),
    epochs=25,
    validation_data=test_set,
    validation_steps=len(test_set),
)

# Saving the model
print("Saving the model...")
classifier.save("CNN/models/catsdogs_V2_model.h5")
print("Model saved successfully!")
