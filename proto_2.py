import os
import cv2
import torch
import numpy as np
import matplotlib.pyplot as plt
from torchvision import transforms
from unet import UNet  # Import UNet model from unet.py
from skimage import measure

# ----- Configuration -----
MODEL_PATH = r"E:\Model\brain-segmentation-pytorch-master\unet.pt"
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
IMAGE_PATH = r"E:\Model\brain-segmentation-pytorch-master\test_image.png"
TUMOR_MIN_AREA = 500  # Minimum pixel size to consider a valid tumor

# Load model
model = UNet(in_channels=1, out_channels=1).to(DEVICE)
model.load_state_dict(torch.load(MODEL_PATH, map_location=DEVICE))
model.eval()

# Transform pipeline
transform = transforms.Compose([
    transforms.ToPILImage(),
    transforms.Resize((256, 256)),
    transforms.Grayscale(),
    transforms.ToTensor()
])

# Load image
image = cv2.imread(IMAGE_PATH, cv2.IMREAD_GRAYSCALE)
input_tensor = transform(image).unsqueeze(0).to(DEVICE)

# Predict
with torch.no_grad():
    output = model(input_tensor)
    pred_mask = torch.sigmoid(output).squeeze().cpu().numpy()

# Threshold
binary_mask = (pred_mask > 0.5).astype(np.uint8)

# ----- Remove small false positives -----
labels = measure.label(binary_mask, connectivity=2)
mask_filtered = np.zeros_like(binary_mask)

for region in measure.regionprops(labels):
    if region.area >= TUMOR_MIN_AREA:
        mask_filtered[tuple(zip(*region.coords))] = 1

# Final classification
if np.sum(mask_filtered) > 0:
    print("Tumor Detected")
else:
    print("No Tumor Detected")

# Visualization
plt.figure(figsize=(8, 4))
plt.subplot(1, 3, 1)
plt.imshow(image, cmap="gray")
plt.title("Original MRI")
plt.axis("off")

plt.subplot(1, 3, 2)
plt.imshow(binary_mask, cmap="gray")
plt.title("Raw Prediction")
plt.axis("off")

plt.subplot(1, 3, 3)
plt.imshow(mask_filtered, cmap="gray")
plt.title("Filtered Prediction")
plt.axis("off")

plt.tight_layout()
plt.show()
