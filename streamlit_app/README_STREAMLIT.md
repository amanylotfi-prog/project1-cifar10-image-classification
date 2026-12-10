# Streamlit demo — CIFAR-10, VGG16 fine-tuned (87.56% test accuracy)

## What this is
A small web page where you upload a photo and the fine-tuned VGG16 model
predicts which of the 10 CIFAR-10 classes it is:
airplane, automobile, bird, cat, deer, dog, frog, horse, ship, truck.

## Run it (locally)
1. In Colab, run the VGG16 notebook to the end. The last cell
   ("Optional: save the fine-tuned model") saves
   `vgg16_cifar10_finetuned.keras` to your Google Drive — download that file.
2. Put `vgg16_cifar10_finetuned.keras` in this folder, next to `app.py`.
3. Install: `pip install -r requirements.txt`
4. Run: `streamlit run app.py`
5. Open the link Streamlit prints (usually http://localhost:8501),
   upload a photo, and read the prediction + top-3 probabilities.

## Deploy it (Streamlit Community Cloud, free)
1. Push this folder to GitHub.
2. At share.streamlit.io, choose the repo, branch, and `app.py` as the main file.
3. No need to upload the model anywhere: `app.py` downloads
   `vgg16_cifar10_finetuned.keras` (116 MB) from Google Drive automatically
   on first run if it is not next to `app.py`. The file is too large for
   GitHub's 100 MB limit, which is why it lives on Drive, not in the repo.

## Why the app does not preprocess the image itself
The saved model already contains, in order: RandomFlip / RandomRotation
(training only, off when predicting), Resizing to 64x64, and
`preprocess_input` (RGB to BGR, subtract ImageNet means). So the app only
shrinks the uploaded photo to 32x32 and hands it to the model raw (0-255).
Preprocessing it again in the app would be doing it twice.

## Numbers (final corrected run, Dec 7, 2026, Colab T4)
- VGG16 fine-tuned: test accuracy 0.8756, test loss 0.4397
- VGG16 head-only: validation accuracy 0.7708, validation loss 0.6810
- From-scratch CNN: test accuracy 0.8369, test loss 0.5225
- Difference: +3.87 points, one run, no seed.
