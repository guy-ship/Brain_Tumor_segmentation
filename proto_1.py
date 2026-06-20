import os
import cv2
import torch
import numpy as np
import matplotlib.pyplot as plt
from torchvision import transforms
from unet import UNet  # Import UNet model from unet.py

# ----- Configuration -----
MODEL_PATH = r'E:\Model\brain-segmentation-pytorch-master\unet.pt'
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
IMAGE_PATH = r"E:\Model\brain-segmentation-pytorch-master\Y2.jpg"
# Set your test image path

# ----- Load Model -----
model = UNet(in_channels=3, out_channels=1).to(DEVICE)
model.load_state_dict(torch.load(MODEL_PATH, map_location=DEVICE))
model.eval()

# ----- Preprocess Image -----
def preprocess_image(image_path):
    if not os.path.exists(image_path):
        raise FileNotFoundError(f"Image not found at {image_path}")

    img = cv2.imread(image_path)
    img = cv2.resize(img, (512, 512))  # assuming 256x256 input
    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                             std=[0.229, 0.224, 0.225])
    ])
    tensor_img = transform(img_rgb).unsqueeze(0).to(DEVICE)
    return img, tensor_img

# ----- Predict Mask -----
def predict_mask(image_tensor):
    with torch.no_grad():
        output = model(image_tensor)
        pred_mask = output[0, 0].cpu().numpy()

        # Debug: show raw prediction heatmap
        plt.imshow(pred_mask, cmap='gray')
        plt.title("Raw Prediction Heatmap")
        plt.axis('off')
        plt.show()

        binary_mask = (pred_mask > 0.3).astype(np.uint8)  # lowered threshold
        return binary_mask

# ----- Visualize Result -----
def visualize_result(original_img, mask):
    original_img_rgb = cv2.cvtColor(original_img, cv2.COLOR_BGR2RGB)
    mask_resized = cv2.resize(mask, (original_img.shape[1], original_img.shape[0]))
    tumor_area = mask_resized.sum()

    color_img = original_img_rgb.copy()
    if tumor_area > 20:  # lowered area requirement
        label = "Tumor Detected😢"
        contours, _ = cv2.findContours(mask_resized, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        for cnt in contours:
            if cv2.contourArea(cnt) > 10:  # lowered contour area requirement
                x, y, w, h = cv2.boundingRect(cnt)
                cv2.rectangle(color_img, (x, y), (x + w, y + h), (0, 255, 0), 2)
                cv2.putText(color_img, "Tumor", (x, y - 10), cv2.FONT_HERSHEY_SIMPLEX,
                            0.6, (0, 255, 0), 2)
                cv2.drawContours(color_img, [cnt], -1, (255, 0, 0), 1)
    else:
        label = "Normal😁"

    plt.imshow(color_img)
    plt.title(label)
    plt.axis('off')
    plt.show()
    print(label)

# ----- Run -----
if __name__ == "__main__":
    original_img, tensor_img = preprocess_image(IMAGE_PATH)
    mask = predict_mask(tensor_img)
    visualize_result(original_img, mask)
