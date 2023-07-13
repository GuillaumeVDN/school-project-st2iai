import os
import random


# select a random dog image in the 'dataset/test_set/dogs' folder
def get_random_file(path):
    files = []
    for dirname, dirnames, filenames in os.walk(path):
        for filename in filenames:
            files.append(os.path.join(dirname, filename))
    return random.choice(files)
