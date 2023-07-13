from keras.preprocessing.image import ImageDataGenerator
from keras.models import load_model
import numpy as np

# Chargement du modèle
loaded_model = load_model("CNN/models/catsdogs_V2_model.h5")

test_datagen = ImageDataGenerator(rescale=1.0 / 255)

print("Making new predictions...")

test_set = test_datagen.flow_from_directory(
    "archive/dataset/test_set",
    target_size=(64, 64),
    batch_size=32,
    class_mode="categorical",
)

print("len test_set: ", len(test_set))

correct_prediction = 0
incorrect_prediction = 0

if loaded_model:
    for i in range(len(test_set)):
        images, labels = test_set[i]

        predictions = loaded_model.predict(images)
        predictions = np.round(
            predictions
        ).flatten()  # Arrondir les prédictions à 0 ou 1

        all_labels = []

        for label in labels:
            for i in range(len(label)):
                all_labels.append(label[i])

        for j in range(len(predictions)):
            if predictions[j] == all_labels[j]:
                correct_prediction += 1
            else:
                incorrect_prediction += 1

if correct_prediction + incorrect_prediction > 0:
    accuracy = correct_prediction / (correct_prediction + incorrect_prediction)
else:
    accuracy = 0

print("Total processed images: ", correct_prediction + incorrect_prediction)
print("Correct predictions: ", correct_prediction)
print("Incorrect predictions: ", incorrect_prediction)
print("Accuracy: ", round(accuracy * 100, 5), "%")
