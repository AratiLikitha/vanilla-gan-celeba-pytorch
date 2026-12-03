# Vanilla GAN - CelebA Face Generation

Trained a Vanilla GAN in PyTorch to generate 64x64 human faces from random noise.

### Dataset
CelebA - 202,599 images, CenterCrop(178) -> Resize(64x64) -> Normalize

### Model
- **Generator:** Noise (100-dim) -> 256 -> 512 -> 1024 -> 64x64x3 Image, Tanh
- **Discriminator:** Flatten 64x64x3 -> 1024 -> 512 -> 256 -> 1, Sigmoid
- **Loss:** BCELoss
- **Optimizer:** Adam (lr=0.0002, betas=0.5, 0.999)
- **Batch Size:** 128, Epochs: 5

### Results
Generator loss decreases and generated faces become sharper from Epoch 1 to Epoch 5.

### How to Run
pip install torch torchvision matplotlib
jupyter notebook vanilla_gan.ipynb
