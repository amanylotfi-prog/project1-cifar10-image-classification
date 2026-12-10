# Streamlit demo — CIFAR-10, VGG16 fine-tuned (87.56% test accuracy)

## What this is
A small web page where you upload a photo and the fine-tuned VGG16 model
predicts which of the 10 CIFAR-10 classes it is:
airplane, automobile, bird, cat, deer, dog, frog, horse, ship, truck.

## Run it (locally)
1. In Colab, run the VGG16 notebook to the end. Step 14 saves
   `vgg16_cifar10_finetuned.keras` — download that file.
2. Put `vgg16_cifar10_finetuned.keras` in this folder, next to `app.py`.
3. Install: `pip install -r requirements.txt`
4. Run: `streamlit run app.py`
5. Open the link Streamlit prints (usually http://localhost:8501),
   upload a photo, and read the prediction + top-3 probabilities.

## Deploy it (Streamlit Community Cloud, free)
1. Push this folder to GitHub.
2. At share.streamlit.io, choose the repo, branch, and `app.py` as the main file.
3. Upload `vgg16_cifar10_finetuned.keras` to the repo first — the app
   cannot load a model file that is not in the repo.
   Note: the file is about 60 MB (VGG16 convolutional part only, no top),
   so GitHub may need Git LFS for files over 100 MB only; this one fits.

## Why the app does not preprocess the image itself
The saved model already contains, in order: RandomFlip / RandomRotation
(training only, off when predicting), Resizing to 64x64, and
`preprocess_input` (RGB to BGR, subtract ImageNet means). So the app only
shrinks the uploaded photo to 32x32 and hands it to the model raw (0-255).
Preprocessing it again in the app would be doing it twice.

## Numbers (final corrected run, Dec 7, 2026, Colab T4)
- VGG16 fine-tuned: test accuracy 0.8736, test loss 0.4416
- VGG16 head-only: validation accuracy 0.7722, validation loss 0.6848
- From-scratch CNN: test accuracy 0.8524, test loss 0.5041
- Difference: +2.12 points, one run, no seed — say "slightly better / comparable".
