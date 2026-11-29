"""
Run from the repo root:
pip install --force-reinstall --no-index --find-links cnn/python-wheels cnn
python cnn/example.py
"""

import cnn

# Use cnn.load to load the digit recognition model
model = cnn.load("cnn/model.bin")

with open("cnn/data/test-images.idx3-ubyte", "rb") as f:
    pixels = f.read()[16:] # skip the 16 byte header
    images = [pixels[i * 784:(i + 1) * 784] for i in range(5)]

with open("cnn/data/test-labels.idx1-ubyte", "rb") as f:
    labels = f.read()[8:] # skip the 8 byte header

# Use model.predict to get predictions back. predict returns [[float]], a list with one entry per image you pass in.
# Each entry is a list of 10 probabilities
for probabilities, label in zip(model.predict(images), labels):
    guess = probabilities.index(max(probabilities))
    print(f"actual {label}, predicted {guess} ({max(probabilities):.0%} sure)")