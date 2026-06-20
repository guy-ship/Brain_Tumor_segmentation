import os
import cv2
import torch
import numpy as np
from torchvision import transforms
from unet import UNet
from tkinter import Tk, Button, filedialog, Label, Frame, messagebox, Entry
from PIL import Image, ImageTk
from reportlab.lib.pagesizes import A4
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Image as RLImage
from reportlab.lib.styles import getSampleStyleSheet
from datetime import datetime

# ----- Configuration -----
MODEL_PATH = r'E:\Model\brain-segmentation-pytorch-master\unet.pt'
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
selected_file = None
last_result_img = None
last_result_label = None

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

# ----- GUI Functions -----
def select_image():
    global selected_file
    file_path = filedialog.askopenfilename(filetypes=[("Image Files", "*.jpg *.png *.jpeg")])
    if file_path:
        selected_file = file_path
        img = Image.open(file_path)
        img.thumbnail((350, 350))
        img_tk = ImageTk.PhotoImage(img)
        image_label.config(image=img_tk)
        image_label.image = img_tk
        status_label.config(text="Image Loaded. Click 'Run Detection'.")

def run_detection():
    global last_result_img, last_result_label
    if not selected_file:
        messagebox.showerror("Error", "Please select an image first.")
        return

    original_img, tensor_img = preprocess_image(selected_file)
    mask = predict_mask(tensor_img)
    result_img_np, label_text = visualize_result(original_img, mask)

    # Store result
    last_result_img = Image.fromarray(result_img_np)
    last_result_label = label_text

    # Display
    display_img = last_result_img.copy()
    display_img.thumbnail((350, 350))
    img_tk = ImageTk.PhotoImage(display_img)

    image_label.config(image=img_tk)
    image_label.image = img_tk
    status_label.config(text=label_text)

def save_report():
    if last_result_img is None or last_result_label is None:
        messagebox.showerror("Error", "No detection result to save.")
        return

    # Get patient details
    name = name_entry.get()
    age = age_entry.get()
    gender = gender_entry.get()
    doctor = doctor_entry.get()

    if not all([name, age, gender, doctor]):
        messagebox.showerror("Error", "Please fill all patient details.")
        return

    save_path = filedialog.asksaveasfilename(defaultextension=".pdf",
                                             filetypes=[("PDF Files", "*.pdf")])
    if not save_path:
        return

    # Save temp image
    temp_img_path = "temp_result.png"
    last_result_img.save(temp_img_path)

    # Create PDF
    doc = SimpleDocTemplate(save_path, pagesize=A4)
    styles = getSampleStyleSheet()
    elements = []

    elements.append(Paragraph("Brain Tumor Detection Report", styles['Title']))
    elements.append(Spacer(1, 12))
    elements.append(Paragraph(f"Patient Name: {name}", styles['Normal']))
    elements.append(Paragraph(f"Age: {age}", styles['Normal']))
    elements.append(Paragraph(f"Gender: {gender}", styles['Normal']))
    elements.append(Paragraph(f"Doctor: {doctor}", styles['Normal']))
    elements.append(Paragraph(f"Date: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}", styles['Normal']))
    elements.append(Spacer(1, 12))
    elements.append(Paragraph(f"Diagnosis Result: {last_result_label}", styles['Heading2']))
    elements.append(Spacer(1, 12))
    elements.append(RLImage(temp_img_path, width=300, height=300))

    doc.build(elements)

    os.remove(temp_img_path)
    messagebox.showinfo("Saved", f"Report saved at {save_path}")

# ----- Tkinter App Layout -----
root = Tk()
root.title("Brain Tumor Detection Tool")
root.geometry("550x750")

# Patient details
Label(root, text="Patient Name:").pack()
name_entry = Entry(root)
name_entry.pack()

Label(root, text="Age:").pack()
age_entry = Entry(root)
age_entry.pack()

Label(root, text="Gender:").pack()
gender_entry = Entry(root)
gender_entry.pack()

Label(root, text="Doctor:").pack()
doctor_entry = Entry(root)
doctor_entry.pack()

# Buttons
frame = Frame(root)
frame.pack(pady=10)

Button(frame, text="Load Image", command=select_image, font=("Arial", 12)).grid(row=0, column=0, padx=5)
Button(frame, text="Run Detection", command=run_detection, font=("Arial", 12)).grid(row=0, column=1, padx=5)
Button(frame, text="Save PDF Report", command=save_report, font=("Arial", 12)).grid(row=0, column=2, padx=5)

# Image preview
image_label = Label(root)
image_label.pack(pady=20)

# Status
status_label = Label(root, text="Fill patient details, load an image, and run detection.", font=("Arial", 14))
status_label.pack(pady=10)

root.mainloop()
