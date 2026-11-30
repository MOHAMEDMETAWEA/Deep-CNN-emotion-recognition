# Emotion Recognition (Happy vs Sad) with a CNN

A TensorFlow/Keras notebook that classifies face images as happy or sad using transfer learning: a MobileNetV2 convolutional base pretrained on ImageNet, with data augmentation and a small classifier head.

> **Status:** learning project (notebook). It is a two-class problem on a small dataset (about 100 images per class) with a tiny validation set, so validation accuracy values near 1.0 in the logs are not a reliable measure of real-world performance.

## What is in the repo

- `Emotion_Recognition.ipynb`: removes unreadable images, loads the data with `image_dataset_from_directory`, trains (frozen base first) and evaluates the model.
- `data/happy`, `data/sad`: the training images.
- `models/`: saved models (`.keras` and `.h5`).
- `logs/`: training logs.

## Run

```bash
pip install tensorflow opencv-python matplotlib pillow
jupyter notebook Emotion_Recognition.ipynb
```

## Tech

Python, TensorFlow/Keras (MobileNetV2), OpenCV, Pillow, Matplotlib.
