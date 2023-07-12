from sklearn.cluster import KMeans
from sklearn.metrics import accuracy_score
from keras.datasets import mnist
import matplotlib.pyplot as plt
import numpy as np
import concurrent.futures
import threading


# Load the MNIST dataset
(X_train, Y_train), (X_test, Y_test) = mnist.load_data()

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
    label_mapping = {}
    for cluster in range(k):
        labels = Y_train[kmeans.labels_ == cluster]
        most_common_label = np.bincount(labels).argmax()
        label_mapping[cluster] = most_common_label

    mapped_predictions = [label_mapping[pred] for pred in Y_pred]
    validation_rate = accuracy_score(Y_test, mapped_predictions)
    print("... validation rate with k = {}: {:.2f}%".format(k, validation_rate * 100))

    # Saving performances
    with lock:
        validation_rates.append((k, validation_rate))


with concurrent.futures.ThreadPoolExecutor(max_workers=5) as executor:
    ks = [2, 3, 4, 5, 10, 15, 20, 50, 100, 150, 200, 300, 500, 1000, 1500]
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
