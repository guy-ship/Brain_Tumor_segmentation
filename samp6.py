import os
import cv2
import torch
import numpy as np
from torchvision import transforms  # kept in case your UNet file depends on it
from unet import UNet
from tkinter import Tk, Button, filedialog, Label, Frame, messagebox, Entry, StringVar, Radiobutton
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
last_confidence = None

# ----- Load Model -----
try:
    model = UNet(in_channels=3, out_channels=1).to(DEVICE)
    state = torch.load(MODEL_PATH, map_location=DEVICE)
    model.load_state_dict(state)
    model.eval()
except Exception as e:
    # Let the GUI show an error later if inference is attempted
    model = None
    print(f"[WARN] Model failed to load: {e}")

# ----- Utility: aspect-ratio resize + pad to 512x512 -----
def resize_and_pad(img, target=512):
    h, w = img.shape[:2]
    scale = target / max(h, w)
    new_w, new_h = int(w * scale), int(h * scale)
    resized = cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_AREA)

    top = (target - new_h) // 2
    bottom = target - new_h - top
    left = (target - new_w) // 2
    right = target - new_w - left

    padded = cv2.copyMakeBorder(resized, top, bottom, left, right,
                                cv2.BORDER_CONSTANT, value=[0, 0, 0])

    meta = {
        "orig_h": h, "orig_w": w,
        "new_h": new_h, "new_w": new_w,
        "top": top, "bottom": bottom, "left": left, "right": right,
        "scale": scale
    }
    return padded, meta

# ----- Preprocess Image -----
def preprocess_image(image_path):
    img_bgr = cv2.imread(image_path)
    if img_bgr is None:
        raise ValueError("Failed to read image. Unsupported format or corrupt file.")
    padded, meta = resize_and_pad(img_bgr, 512)

    # Convert BGR->RGB and scale to [0,1]
    img_rgb = cv2.cvtColor(padded, cv2.COLOR_BGR2RGB)
    tensor_img = torch.from_numpy(img_rgb / 255.0).float()  # (H,W,C)
    tensor_img = tensor_img.permute(2, 0, 1).unsqueeze(0).to(DEVICE)  # (1,3,512,512)

    return img_bgr, tensor_img, meta

# ----- Predict Mask + Postprocess -----
def postprocess_mask(prob_map_512, meta):
    """
    prob_map_512: (512,512) float in [0,1]
    Returns:
      bin_mask_orig: (orig_h, orig_w) uint8 in {0,1}
      prob_map_orig: (orig_h, orig_w) float in [0,1]
    """
    # Otsu threshold on 8-bit
    pm8 = (prob_map_512 * 255).astype(np.uint8)
    _, bin_512 = cv2.threshold(pm8, 0, 1, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    # Remove padding back to scaled size
    t, b, l, r = meta["top"], meta["bottom"], meta["left"], meta["right"]
    bin_cropped = bin_512[t:512 - b, l:512 - r]
    prob_cropped = prob_map_512[t:512 - b, l:512 - r]

    # Resize back to original size (nearest for mask, area/linear for prob)
    orig_h, orig_w = meta["orig_h"], meta["orig_w"]
    bin_orig = cv2.resize(bin_cropped, (orig_w, orig_h), interpolation=cv2.INTER_NEAREST)
    prob_orig = cv2.resize(prob_cropped, (orig_w, orig_h), interpolation=cv2.INTER_LINEAR)

    # Morphological cleanup
    kernel = np.ones((5, 5), np.uint8)
    bin_orig = cv2.morphologyEx(bin_orig, cv2.MORPH_OPEN, kernel)
    bin_orig = cv2.morphologyEx(bin_orig, cv2.MORPH_CLOSE, kernel)

    # Keep only largest connected component (if any)
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(bin_orig.astype(np.uint8), connectivity=8)
    if num_labels > 1:
        # skip label 0 (background)
        areas = stats[1:, cv2.CC_STAT_AREA]
        max_idx = 1 + np.argmax(areas)
        largest = (labels == max_idx).astype(np.uint8)
        bin_orig = largest

    return bin_orig.astype(np.uint8), prob_orig

def predict_mask(image_tensor, meta):
    if model is None:
        raise RuntimeError("Model not loaded. Please verify MODEL_PATH.")
    with torch.no_grad():
        out = model(image_tensor)           # (1,1,512,512) logits
        prob = torch.sigmoid(out)[0, 0].cpu().numpy()  # (512,512)
    bin_mask_orig, prob_map_orig = postprocess_mask(prob, meta)
    return bin_mask_orig, prob_map_orig

# ----- Visualize Result + Confidence -----
def visualize_result(original_img_bgr, bin_mask, prob_map):
    original_img_rgb = cv2.cvtColor(original_img_bgr, cv2.COLOR_BGR2RGB)

    # Compute tumor area and confidence
    area = int(bin_mask.sum())
    if area > 0:
        # mean probability inside predicted region
        conf = float(prob_map[bin_mask == 1].mean())
    else:
        # if no region, use global max as 'confidence of normal' complement
        conf = float(prob_map.max())

    color_img = original_img_rgb.copy()
    label = "Normal"

    if area > 50:  # slightly higher area gate than before
        label = "Tumor Detected"

        # Find contour on the mask to draw bbox(es)
        contours, _ = cv2.findContours(bin_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for cnt in contours:
            if cv2.contourArea(cnt) > 30:
                x, y, w, h = cv2.boundingRect(cnt)
                cv2.rectangle(color_img, (x, y), (x + w, y + h), (0, 255, 0), 2)
                cv2.putText(color_img, "Tumor", (x, max(0, y - 10)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

    return color_img, label, conf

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
    global last_result_img, last_result_label, last_confidence
    if not selected_file:
        messagebox.showerror("Error", "Please select an image first.")
        return
    try:
        original_img, tensor_img, meta = preprocess_image(selected_file)
        bin_mask, prob_map = predict_mask(tensor_img, meta)
        result_img_np, label_text, conf = visualize_result(original_img, bin_mask, prob_map)

        last_result_img = Image.fromarray(result_img_np)
        last_result_label = label_text
        last_confidence = conf

        display_img = last_result_img.copy()
        display_img.thumbnail((350, 350))
        img_tk = ImageTk.PhotoImage(display_img)

        image_label.config(image=img_tk)
        image_label.image = img_tk

        if label_text == "Tumor Detected":
            status_label.config(text=f"{label_text} — Confidence: {conf*100:.1f}%")
        else:
            status_label.config(text=f"{label_text} — Max tumor prob: {conf*100:.1f}%")
    except Exception as e:
        messagebox.showerror("Detection Error", str(e))

def save_report():
    if last_result_img is None or last_result_label is None:
        messagebox.showerror("Error", "No detection result to save.")
        return

    name = name_entry.get().strip()
    age = age_entry.get().strip()
    gender = gender_var.get().strip()
    doctor = doctor_entry.get().strip()

    if not all([name, age, gender, doctor]):
        messagebox.showerror("Error", "Please fill all patient details.")
        return

    save_path = filedialog.asksaveasfilename(defaultextension=".pdf",
                                             filetypes=[("PDF Files", "*.pdf")])
    if not save_path:
        return

    temp_img_path = "temp_result.png"
    try:
        last_result_img.save(temp_img_path)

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
        conf_txt = f" (Confidence: {last_confidence*100:.1f}%)" if last_confidence is not None else ""
        elements.append(Paragraph(f"Diagnosis Result: {last_result_label}{conf_txt}", styles['Heading2']))
        elements.append(Spacer(1, 12))
        elements.append(RLImage(temp_img_path, width=300, height=300))

        doc.build(elements)
        messagebox.showinfo("Saved", f"Report saved at {save_path}")
    except Exception as e:
        messagebox.showerror("Save Error", str(e))
    finally:
        if os.path.exists(temp_img_path):
            try:
                os.remove(temp_img_path)
            except Exception:
                pass

# ----- Tkinter App Layout -----
root = Tk()
root.title("Brain Tumor Detection Tool")
root.geometry("550x780")
root.configure(bg="#f0f8ff")

Label(root, text="Brain Tumor Detection Tool", font=("Arial", 18, "bold"), bg="#f0f8ff", fg="#003366").pack(pady=10)

# Patient details section
form_frame = Frame(root, bg="#e6f2ff", bd=2, relief="ridge", padx=10, pady=10)
form_frame.pack(pady=10, fill="x")

Label(form_frame, text="Patient Name:", bg="#e6f2ff").pack()
name_entry = Entry(form_frame)
name_entry.pack()

Label(form_frame, text="Age:", bg="#e6f2ff").pack()
age_entry = Entry(form_frame)
age_entry.pack()

Label(form_frame, text="Gender:", bg="#e6f2ff").pack()

# Frame for gender buttons (centered)
gender_frame = Frame(form_frame, bg="#e6f2ff")
gender_frame.pack(pady=5)

gender_var = StringVar()
Radiobutton(gender_frame, text="Male", variable=gender_var, value="Male", bg="#e6f2ff").pack(side="left", padx=10)
Radiobutton(gender_frame, text="Female", variable=gender_var, value="Female", bg="#e6f2ff").pack(side="left", padx=10)

Label(form_frame, text="Doctor:", bg="#e6f2ff").pack()
doctor_entry = Entry(form_frame)
doctor_entry.pack()

# Buttons section (centered)
frame = Frame(root, bg="#f0f8ff")
frame.pack(pady=10)

# Center the buttons in grid
for col in range(3):
    frame.grid_columnconfigure(col, weight=1)

def styled_button(master, text, command, bg_color, fg_color):
    return Button(master, text=text, command=command, font=("Arial", 12, "bold"),
                  bg=bg_color, fg=fg_color, activebackground="#003366",
                  activeforeground="white", width=15)

styled_button(frame, "Load Image", select_image, "#4da6ff", "white").grid(row=0, column=0, padx=10, pady=5)
styled_button(frame, "Run Detection", run_detection, "#ff8533", "white").grid(row=0, column=1, padx=10, pady=5)
styled_button(frame, "Save PDF Report", save_report, "#33cc33", "white").grid(row=0, column=2, padx=10, pady=5)

# Image preview
image_label = Label(root, bg="#f0f8ff")
image_label.pack(pady=20)

# Status
status_label = Label(root, text="Fill patient details, load an image, and run detection.",
                     font=("Arial", 14), bg="#f0f8ff", fg="#333333", wraplength=500)
status_label.pack(pady=10)

root.mainloop()
