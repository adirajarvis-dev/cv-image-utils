"""Everyday computer-vision helpers built on OpenCV."""

import cv2


def load_image(path):
    img = cv2.imread(path)
    if img is None:
        raise FileNotFoundError(f"Could not load image: {path}")
    return img


def resize_image(img, width=None, height=None):
    h, w = img.shape[:2]
    if width and not height:
        height = int(h * width / w)
    elif height and not width:
        width = int(w * height / h)
    return cv2.resize(img, (width or w, height or h))


def to_grayscale(img):
    return cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)


def detect_edges(img, low=50, high=150):
    return cv2.Canny(to_grayscale(img), low, high)


def detect_faces(img):
    cascade = cv2.CascadeClassifier(
        cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
    )
    gray = to_grayscale(img)
    return cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5)
