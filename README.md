# Face Mask Detection using CNN (PyTorch)

A Deep Learning project to detect **face masks** in images using a Convolutional Neural Network (CNN) built with **PyTorch**. This project includes **training, testing, single image prediction**, and can be extended for **real-time webcam detection**.

---

## 📖 Table of Contents

1. [Features](#features)
2. [Project Structure](#project-structure)
3. [Installation](#installation)
4. [Usage](#usage)
   - [Training the Model](#training-the-model)
   - [Testing the Model](#testing-the-model)
   - [Predict on Single Image](#predict-on-single-image)
   - [Test through Webcam](#test-through-webcam)
5. [Accuracy](#accuracy)
6. [Future Improvements](#future-improvements)
7. [Notes](#notes)
8. [License](#license)
9. [References](#references)

---

## 🔹 Features

- Detects **Masked** vs **Unmasked** faces.
- Supports **grayscale images** (can be modified for RGB input).
- Includes **train**, **test**, **predict**, and **webcam app** scripts.
- Save and load trained CNN models (`.pth` file).
- Ready to extend for **real-time webcam applications**.

---

## 📁 Project Structure

```

FaceMaskDetection/
│
├── data/
│   ├── Train/
│   │   ├── mask/
│   │   └── no_mask/
│   └── Test/
│       ├── mask/
│       └── no_mask/
│
├── model/
│   └── face_mask.pth         # Trained CNN model
│
├── model.py                  # CNN model architecture
├── train.py                  # Training script
├── app.py                    # Real-time webcam testing
├── test.py                   # Testing script
├── predict.py                # Single image prediction script
├── README.md                 # Project overview
└── requirements.txt          # Python dependencies

````

---

## 🛠️ Installation

1. Clone the repository:

```bash
git clone https://github.com/yourusername/FaceMaskDetection.git
cd FaceMaskDetection
````

2. Install dependencies:

```bash
pip install -r requirements.txt
```

**Dependencies include:**

* torch
* torchvision
* Pillow
* numpy
* CustomTkinter (optional, for Webcam GUI)

---

## ⚙️ Usage

### Training the Model

```bash
python train.py
```

* Trains the CNN on `data/Train/` images.
* Saves the model as `model/face_mask.pth`.

---

### Testing the Model

```bash
python test.py
```

* Evaluates accuracy on `data/Test/`.
* Prints **test accuracy**.

---

### Predict on Single Image

```bash
python predict.py
```

* Change the path of the image inside the script:

```python
image_path = "data/Test/mask/sample1.png"
```

* Outputs: `"Face With Mask"` or `"Face Without Mask"`.

---

### Test through Webcam

```bash
python app.py
```

* Test this model using your webcam.
* Show faces with and without masks.
* Outputs: `"Face With Mask"` or `"Face Without Mask"` in real-time.

---

## 📈 Accuracy

* Current accuracy (example): **85.63% on Test Set**
* Accuracy can be improved by:

  * Adding more training images (diverse dataset)
  * Data augmentation (flip, rotation, brightness)
  * Using pretrained CNN models (ResNet, MobileNet)
  * Increasing epochs and dataset size

---

## 🔄 Future Improvements

* Build a **GUI application** for easy usage.
* Multi-class mask detection (correct mask / incorrect mask / no mask)
* Ensemble models or transfer learning for higher accuracy
* Real-time face detection with bounding boxes

---

## 💡 Notes

* Ensure images are **grayscale 128×128** or modify `model.py` for RGB input.
* Adjust **batch size**, **learning rate**, and **epochs** in `train.py` as needed.
* Balanced datasets (equal masked/unmasked faces) improve model performance.

---

## 🔗 References

* [PyTorch Documentation](https://pytorch.org/docs/stable/index.html)
* [Face Mask Detection Dataset - Kaggle][(https://www.kaggle.com/omkargurav/face-mask-dataset])
* [CNN Tutorial - PyTorch](https://pytorch.org/tutorials/beginner/blitz/cifar10_tutorial.html)

```

---

If you want, I can make an **even more polished version with GitHub badges, GIF demo placeholders, and emojis** so it looks visually striking on your GitHub homepage.  

Do you want me to do that next?
```
