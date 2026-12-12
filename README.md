# Deep-Learning

Practice work from a deep learning course. Each project lives in its own folder with its own README, and the root README is only here to point at them.

## Intel Image Classification

`Intel-Image-Classification/` - image classification on the [Kaggle Intel Image Classification dataset](https://www.kaggle.com/datasets/puneet6060/intel-image-classification) (buildings, forest, glacier, mountain, sea, street). The notebook trains a custom CNN, compares it with MobileNetV2 transfer learning, and uses Grad-CAM to show which regions of an image pushed a prediction. Details: `Intel-Image-Classification/README.md`.

## AG News Topic Classification

`AG-News-Topic-Classification-NLP/` - sorting English news text into four topics. It compares classical models (TF-IDF with Linear SVM, Naive Bayes) against recurrent neural networks on the same 16,000 training articles and the full 7,600 article test set. The best model, TF-IDF + Linear SVM at 90.4% test accuracy, is served through a Streamlit app that also shows model decision scores. Setup and results: `AG-News-Topic-Classification-NLP/README.md`.


## Fashion-MNIST and Footwear GANs

`Fashion-MNIST-CycleGAN-GAN/` - two image-generation projects: a conditional GAN for Fashion-MNIST and a CycleGAN for translating between footwear categories. Notebooks: `Fashion-MNIST-CycleGAN-GAN/Conditional GAN FashionMNIST.ipynb` and `Fashion-MNIST-CycleGAN-GAN/cyclegan-footwear.ipynb`.


## AutoEncoder

`AutoEncoder/` - a convolutional variational autoencoder trained on the Kaggle 50k celebrity faces image dataset, written in TensorFlow and made to run on a Colab T4 GPU. The notebook builds the encoder and decoder, trains on 64x64 faces, plots the total, reconstruction and KL losses, and ends by generating new faces from random latent vectors. Notebook: `AutoEncoder/VAE_Celebrity_Faces.ipynb`.
