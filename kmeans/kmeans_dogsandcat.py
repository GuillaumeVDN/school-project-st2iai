from sklearn.cluster import KMeans
from sklearn.metrics import accuracy_score
from keras.preprocessing.image import ImageDataGenerator
import matplotlib.pyplot as plt
import numpy as np
import concurrent.futures
import threading

# Paths for training and test datasets
train_path = "../archive/dataset/training_set"
test_path = "../archive/dataset/test_set"

# Initialize ImageDataGenerators
train_datagen = ImageDataGenerator(rescale=1./255)
test_datagen = ImageDataGenerator(rescale=1./255)

train_generator = train_datagen.flow_from_directory(
    train_path,
    target_size=(28, 28),
    batch_size=60000,  # Use a value that can encompass your dataset size
    color_mode='grayscale',
    class_mode='sparse')

test_generator = test_datagen.flow_from_directory(
    test_path,
    target_size=(28, 28),
    batch_size=10000,  # Use a value that can encompass your dataset size
    color_mode='grayscale',
    class_mode='sparse')

# Load the datasets
X_train, Y_train = next(train_generator)
X_test, Y_test = next(test_generator)

# Flatten the images
X_train = X_train.reshape(len(X_train), -1)
X_test = X_test.reshape(len(X_test), -1)

# Test with multiple values of k
validation_rates = []
lock = threading.Lock()

def process_k(k):
    print("Computing with k = " + str(k))

    # Building the visual vocabulary with KMeans
    kmeans = KMeans(n_clusters=k, n_init=10)
    kmeans.fit(X_train)

    # print("... making new predictions")
    Y_pred = kmeans.predict(X_test)

    # print("... calculating correct prediction rate")
    k_commons = {}
    for ki in range(k):
        labels = Y_train[kmeans.labels_ == ki]
        k_commons[ki] = np.bincount(labels.astype('int')).argmax()

    Y_pred = [k_commons[pred] for pred in Y_pred]
    validation_rate = accuracy_score(Y_test, Y_pred)
    print("... validation rate with k = {}: {:.2f}%".format(k, validation_rate * 100))

    # Saving performances
    with lock:
        validation_rates.append((k, validation_rate))

with concurrent.futures.ThreadPoolExecutor(max_workers=10) as executor:
    ks = [100, 125, 150, 200]
    executor.map(process_k, ks)

# Sorting and displaying performances
validation_rates.sort(key=lambda v: v[1], reverse=True)
for k, validation_rate in validation_rates:
    print("k = {}, validation rate: {:.2f}%".format(k, validation_rate * 100))

# Plotting performance
print("Plotting validation rates...")
validation_rates.sort(key=lambda v: v[0])
x = [v[0] for v in validation_rates]
y = [v[1] for v in validation_rates]

plt.plot(x, y)
plt.xlabel("k")
plt.ylabel("validation rate")
plt.show()
