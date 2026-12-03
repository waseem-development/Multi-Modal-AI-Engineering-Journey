import numpy as np
import cv2

SIZE =  32
labels = ["dog", "cat", "panda"]
np.random.seed(1)

wieght = np.random.randn(3, 3072)
bias = np.random.randn(3)

original_image = cv2.imread("panda.jpeg")
img = cv2.resize(original_image, (SIZE, SIZE)).flatten()  
scores = wieght.dot(img) + bias

print(scores)