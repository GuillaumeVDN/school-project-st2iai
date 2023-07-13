import cv2
import numpy as np
import matplotlib.pyplot as plt
from utils import get_random_file

orb = cv2.ORB_create()  # type: ignore

random_file = get_random_file("../archive/dataset/test_set/")

print("File selected:\n>>>", random_file)

im = cv2.imread(random_file)
plt.imshow(im)


# Function for plotting keypoints
def draw_keypoints(vis, keypoints, color=(0, 255, 255)):
    for kp in keypoints:
        x, y = kp.pt
        plt.imshow(cv2.circle(vis, (int(x), int(y)), 2, color))


# Plotting the keypoints
kp = orb.detect(im, None)
kp, des = orb.compute(im, kp)
img = draw_keypoints(im, kp)
plt.show()
