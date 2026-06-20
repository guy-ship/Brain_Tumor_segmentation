import os
import cv2
import torch
import numpy as np
from datetime import datetime
from torchvision import transforms
from unet import UNet
from tkinter import Tk, Button, filedialog, Label, Entry, StringVar, Frame
from PIL import Image, ImageTk
from reportlab.lib.pagesizes import A4
from reportlab.pdfgen import canvas

# ----- Configuration -----
MODEL_PATH = r'E:\Model\brain-segmentation-pytorch-master\unet.pt'
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ----- Load Model -----
model = UNet(in_channels=3, out_channels=1).to(DEVICE)
model.load_state_dict(torch.load(MODEL_PATH, map_location=DEVICE))
model.eval()

# ----- Preprocess Image -----
def preprocess_image(image_path):
    img = cv2.imread(image_path)
    img = cv2.resize(img, (512, 512))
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
        binary_mask = (pred_mask > 0.3).astype(np.uint8)
        return binary_mask

# ----- Visualize Result -----
def visualize_result(original_img, mask):
    original_img_rgb = cv2.cvtColor(original_img, cv2.COLOR_BGR2RGB)
    mask_resized = cv2.resize(mask, (original_img.shape[1], original_img.shape[0]))
    tumor_area = mask_resized.sum()
    color_img = original_img_rgb.copy()

    if tumor_area > 20:
        label = "Tumor Detected 😢"
        contours, _ = cv2.findContours(mask_resized, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for cnt in contours:
            if cv2.contourArea(cnt) > 10:
                x, y, w, h = cv2.boundingRect(cnt)
                cv2.rectangle(color_img, (x, y), (x + w, y + h), (0, 255, 0), 2)
                cv2.putText(color_img, "Tumor", (x, y - 10), cv2.FONT_HERSHEY_SIMPLEX,
                            0.6, (0, 255, 0), 2)
    else:
        label = "Normal 😁"
    return color_img, label

# ----- Save Report -----
def save_report(patient_name, patient_age, patient_id, diagnosis, image_path):
    report_filename = f"BrainTumorReport_{patient_id}.pdf"
    c = canvas.Canvas(report_filename, pagesize=A4)
    c.setFont("Helvetica-Bold", 18)
    c.drawString(100, 800, "Brain Tumor Detection Report")
    c.setFont("Helvetica", 12)
    c.drawString(100, 770, f"Patient Name: {patient_name}")
    c.drawString(100, 750, f"Patient Age: {patient_age}")
    c.drawString(100, 730, f"Patient ID: {patient_id}")
    c.drawString(100, 710, f"Date: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    c.drawString(100, 690, f"Diagnosis: {diagnosis}")
    c.drawImage(image_path, 100, 400, width=300, height=250)
    c.save()
    print(f"Report saved as {report_filename}")

# ----- GUI Logic -----
def select_image():
    global last_result_img_path
    file_path = filedialog.askopenfilename(filetypes=[("Image Files", "*.jpg *.png *.jpeg")])
    if file_path:
        original_img, tensor_img = preprocess_image(file_path)
        mask = predict_mask(tensor_img)
        result_img, label_text = visualize_result(original_img, mask)

        # Save temp result image
        last_result_img_path = "temp_result.jpg"
        cv2.imwrite(last_result_img_path, cv2.cvtColor(result_img, cv2.COLOR_RGB2BGR))

        # Display result
        result_img_pil = Image.fromarray(result_img)
        result_img_tk = ImageTk.PhotoImage(result_img_pil)
        image_label.config(image=result_img_tk)
        image_label.image = result_img_tk
        status_label.config(text=label_text)

def generate_report():
    if not last_result_img_path:
        status_label.config(text="Please upload and analyze an image first!")
        return
    save_report(name_var.get(), age_var.get(), id_var.get(), status_label.cget("text"), last_result_img_path)
    status_label.config(text="Report Generated ✅")

# ----- Tkinter Window -----
root = Tk()
root.title("Brain Tumor Detection App")
root.geometry("800x700")

# Patient Info Frame
info_frame = Frame(root)
info_frame.pack(pady=10)
Label(info_frame, text="Name:").grid(row=0, column=0)
name_var = StringVar()
Entry(info_frame, textvariable=name_var).grid(row=0, column=1)
Label(info_frame, text="Age:").grid(row=0, column=2)
age_var = StringVar()
Entry(info_frame, textvariable=age_var).grid(row=0, column=3)
Label(info_frame, text="Patient ID:").grid(row=1, column=0)
id_var = StringVar()
Entry(info_frame, textvariable=id_var).grid(row=1, column=1)

# Buttons
Button(root, text="Select MRI Image", command=select_image, font=("Arial", 14)).pack(pady=5)
Button(root, text="Generate Report", command=generate_report, font=("Arial", 14)).pack(pady=5)

# Image Display
image_label = Label(root)
image_label.pack()

# Status
status_label = Label(root, text="", font=("Arial", 16))
status_label.pack(pady=10)

last_result_img_path = None
root.mainloop()
