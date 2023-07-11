# from keras.datasets import mnist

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
from keras.layers import Conv2D, MaxPooling2D, Flatten, Dense
from keras.preprocessing.image import ImageDataGenerator
from keras.datasets import mnist

# Load the MNIST dataset
(X_train, Y_train), (X_test, Y_test) = mnist.load_data()

# Reshape the input data to match the input shape of the first convolutional layer
X_train = X_train.reshape(X_train.shape[0], 28, 28, 1)
X_test = X_test.reshape(X_test.shape[0], 28, 28, 1)

# Initialising the CNN
print("Initializing the CNN...")
classifier = Sequential()

# Step 1 - Convolution
print("Step 1 - Convolution...")
classifier.add(Conv2D(32, (3, 3), input_shape=(28, 28, 1), activation="relu"))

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
classifier.add(Dense(units=10, activation="softmax"))

# Compiling the CNN
print("Compiling the CNN...")
classifier.compile(
    optimizer="adam", loss="sparse_categorical_crossentropy", metrics=["accuracy"]
)

# Part 2 - Fitting the CNN to the images
print("Fitting the CNN to the images...")
train_datagen = ImageDataGenerator(
    rescale=1.0 / 255, shear_range=0.2, zoom_range=0.2, horizontal_flip=True
)

test_datagen = ImageDataGenerator(rescale=1.0 / 255)

training_set = train_datagen.flow(X_train, Y_train, batch_size=32)

test_set = test_datagen.flow(X_test, Y_test, batch_size=32)

classifier.fit(
    training_set,
    steps_per_epoch=len(training_set),
    epochs=25,
    validation_data=test_set,
    validation_steps=len(test_set),
)

# Saving the model
print("Saving the model...")
classifier.save("mnist_model.h5")
print("Model saved successfully!")
