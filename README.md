# Project 1 - Deep Learning: Image Classification with CNN

[Try the live demo](https://project1-cifar10-image-classification-tlyfhvpvteahxwqleuzcag.streamlit.app/)

Ironhack AI Engineering bootcamp, Project 1.
Goal: classify CIFAR-10 images (60,000 images, 32x32, 10 classes) with a CNN built from scratch, then beat it with transfer learning.

## What's in this repo

- `2-Project1_CIFAR10_CNN_improved.ipynb` - the from-scratch CNN. Data prep and augmentation, the model design, training with early stopping, and full evaluation (accuracy, precision, recall, F1, confusion matrix).
- `1-3-Project1_VGG16_transfer_learning.ipynb` - transfer learning with VGG16: train a new head with the base frozen, then fine-tune the last VGG block. Ends with a side-by-side comparison of both models.
- `requirements.txt` - what you need to run the notebooks.
- `data/` - 10 CIFAR-10 test images, one per class.
- `demo-images/` - 10 full-size photos, one per class, for trying the app.
- `cifar10-project-report.pdf` - project report for submission (4 pages).
- `cifar10-project-presentation.pptx` - presentation (18 slides).
- `streamlit_app/app.py` - demo app (upload images, get predictions).

## Results (measured, on the CIFAR-10 test set)

| Model | Test accuracy |
|---|---|
| From-scratch improved CNN | 83.69% (runs vary a little, no fixed seed) |
| VGG16, head-only training | 77.08% validation |
| VGG16, fine-tuned (best model) | 87.56% |

The fine-tuned VGG16 is the best model: the pretrained ImageNet filters already know edges, textures and shapes, so fine-tuning the last block on CIFAR-10 beats training from scratch with the same data.

Latest runs: improved CNN 83.69% (test loss 0.5225), VGG16 fine-tuned 87.56% (test loss 0.4397).

## How to run

1. Open a notebook in Google Colab (a GPU runtime helps a lot).
2. Run all cells top to bottom. CIFAR-10 downloads automatically through Keras.
3. To reproduce exactly: `pip install -r requirements.txt`.

## The app

The best model is deployed in a small Streamlit app: upload one or more images and get the predicted class with probabilities for all 10 classes.

The app needs `vgg16_cifar10_finetuned.keras` (116 MB) placed next to `streamlit_app/app.py`. The weights file is too large for GitHub (100 MB limit), so it is shared by Google Drive link, not in this repo: https://drive.google.com/file/d/1GDyyRUS8_F15iSNSa8WwyxH8IGhOdeLJ/view Run it with `streamlit run streamlit_app/app.py` after `pip install -r requirements.txt`.
