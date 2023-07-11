import os
import cv2
import numpy as np
from scipy.cluster.vq import vq
from sklearn.cluster import MiniBatchKMeans
from sklearn.preprocessing import StandardScaler

import utils

# Paramètres
k = 256  # au-dessus, trop de pertes et faux positifs
sift = cv2.SIFT_create()
scale = StandardScaler()

# Chemin vers le dossier des images
dataset_path = "archive/dataset/test_set/"

# Extraction des descripteurs pour toutes les images
print("Extracting descriptors...")

image_descriptors = []
image_dataset = []
image_labels = []
label_id = 0
labels_id_map = {}

for label_name in os.listdir(dataset_path):
    print("... processing label: " + label_name)

    class_folder = os.path.join(dataset_path, label_name)
    if os.path.isdir(class_folder):
        labels_id_map[label_id] = label_name

        for image_name in os.listdir(class_folder):
            image_path = os.path.join(class_folder, image_name)
            image = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)

            if image is not None:
                _, descriptors = sift.detectAndCompute(image, None)

                if descriptors is not None:
                    image_dataset.append(image)
                    image_labels.append(label_id)
                    image_descriptors.extend(descriptors)

        label_id += 1

# Construction du vocabulaire visuel avec KMeans
print("Building visual vocabulary...")
kmeans = MiniBatchKMeans(n_clusters=k, random_state=0)
kmeans.fit(image_descriptors)
voc = kmeans.cluster_centers_

# Histogrammes de mots visuels pour chaque image
print("Building visual word histograms...")
im_features = np.zeros((len(image_dataset), k), "float32")
desc_start_idx = 0
for i in range(len(image_dataset)):
    _, descriptors = sift.detectAndCompute(image_dataset[i], None)
    desc_end_idx = desc_start_idx + descriptors.shape[0]
    words, _ = vq(image_descriptors[desc_start_idx:desc_end_idx], voc)
    for w in words:
        im_features[i][w] += 1
    desc_start_idx = desc_end_idx

# Normalisation des histogrammes
print("Normalizing histograms...")
im_features = scale.fit_transform(im_features)

# Classification avec SVM
print("Training SVM...")
svm = cv2.ml.SVM_create()
svm.setType(cv2.ml.SVM_C_SVC)
svm.setKernel(cv2.ml.SVM_LINEAR)
svm.train(im_features, cv2.ml.ROW_SAMPLE, np.array(image_labels))

# Prédiction
print("Predicting all...")

correct_predictions = 0
total_predictions = 0

for label_id, label_name in labels_id_map.items():
    class_folder = os.path.join(dataset_path, label_name)
    if os.path.isdir(class_folder):
        for image_name in os.listdir(class_folder):
            image_path = os.path.join(class_folder, image_name)
            img = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
            _, descriptors = sift.detectAndCompute(img, None)
            words, _ = vq(descriptors, voc)
            hist = np.zeros((1, k), "float32")
            for w in words:
                hist[0][w] += 1
            hist = scale.transform(hist)
            prediction = svm.predict(hist)[1][0][0]
            if prediction == label_id:
                correct_predictions += 1
            total_predictions += 1

validation_rate = correct_predictions / total_predictions
print("Validation rate: {:.2f}%".format(validation_rate * 100))
