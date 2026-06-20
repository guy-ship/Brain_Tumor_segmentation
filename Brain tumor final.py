import os
import cv2
import torch
import numpy as np
from torchvision import transforms
from unet import UNet
from tkinter import Tk, Button, filedialog, Label, Frame, messagebox, Entry, StringVar, Radiobutton, LabelFrame
from PIL import Image, ImageTk
from reportlab.lib.pagesizes import A4
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Image as RLImage, Table, TableStyle
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.lib import colors
from datetime import datetime

# ----- Configuration -----
MODEL_PATH = r'E:\Model\brain-segmentation-pytorch-master\unet.pt'
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
selected_file = None
last_result_img = None
last_analysis_results = None

# ----- Load Model -----
model = UNet(in_channels=3, out_channels=1).to(DEVICE)
model.load_state_dict(torch.load(MODEL_PATH, map_location=DEVICE))
model.eval()

# ----- Helper Functions for Medical Analysis -----
def calculate_tumor_area(mask):
    """
    Calculate tumor area percentage relative to the full image.
    
    Args:
        mask: Binary tumor mask
        
    Returns:
        Float: Tumor area percentage (0-100)
    """
    tumor_pixels = np.sum(mask == 1)
    total_pixels = mask.shape[0] * mask.shape[1]
    area_percent = (tumor_pixels / total_pixels) * 100 if total_pixels > 0 else 0
    return round(area_percent, 2)

def calculate_severity(area_percentage):
    """
    Classify tumor severity based on area percentage.
    
    Args:
        area_percentage: Float value of tumor percentage
        
    Returns:
        String: Severity classification
    """
    if area_percentage <= 1:
        return "Mild"
    elif area_percentage <= 3:
        return "Moderate"
    else:
        return "Severe"

def detect_hemisphere(mask):
    """
    Detect whether the tumor is in left or right hemisphere.
    
    Args:
        mask: Binary tumor mask
        
    Returns:
        String: "Left Hemisphere", "Right Hemisphere", or "Bilateral"
    """
    height, width = mask.shape
    mid_point = width // 2
    
    left_area = np.sum(mask[:, :mid_point] == 1)
    right_area = np.sum(mask[:, mid_point:] == 1)
    
    if left_area == 0 and right_area == 0:
        return "No Tumor Detected"
    elif left_area > right_area * 1.5:
        return "Left Hemisphere"
    elif right_area > left_area * 1.5:
        return "Right Hemisphere"
    else:
        return "Bilateral"

def get_tumor_bbox(mask):
    """
    Get tumor bounding box dimensions with robust contour detection for small tumors.
    
    Args:
        mask: Binary tumor mask
        
    Returns:
        Dict: Contains x, y, w, h, and formatted string
    """
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    if not contours:
        return {"x": 0, "y": 0, "w": 0, "h": 0, "area": 0, "formatted": "No tumor detected"}
    
    # Get the largest contour - lowered threshold to detect small tumors
    significant_contours = [cnt for cnt in contours if cv2.contourArea(cnt) > 3]
    
    if not significant_contours:
        return {"x": 0, "y": 0, "w": 0, "h": 0, "area": 0, "formatted": "No tumor detected"}
    
    largest_contour = max(significant_contours, key=cv2.contourArea)
    x, y, w, h = cv2.boundingRect(largest_contour)
    
    return {
        "x": x,
        "y": y,
        "w": w,
        "h": h,
        "area": cv2.contourArea(largest_contour),
        "formatted": f"{w} × {h} pixels"
    }

# ----- Preprocess Image -----
def preprocess_image(image_path):
    """
    Preprocess image with histogram equalization and normalization for better tumor detection.
    """
    img = cv2.imread(image_path)
    
    # Apply histogram equalization for better contrast
    img_gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    img_eq = cv2.equalizeHist(img_gray)
    img = cv2.cvtColor(img_eq, cv2.COLOR_GRAY2BGR)
    
    # Resize for model input
    img = cv2.resize(img, (512, 512))
    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

    # Normalize for neural network
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                             std=[0.229, 0.224, 0.225])
    ])
    tensor_img = transform(img_rgb).unsqueeze(0).to(DEVICE)
    return img, tensor_img

# ----- Predict Mask with Adaptive Thresholding and Enhancement -----
def predict_mask(image_tensor):
    """
    Predict tumor mask with adaptive threshold and morphological enhancement.
    Returns mask and diagnostic information.
    """
    with torch.no_grad():
        output = model(image_tensor)
        pred_mask = output[0, 0].cpu().numpy()
        
        # Debug: Print prediction statistics
        max_pred = np.max(pred_mask)
        mean_pred = np.mean(pred_mask)
        
        print(f"Max prediction value: {max_pred:.6f}")
        print(f"Mean prediction value: {mean_pred:.6f}")
        
        # Adaptive threshold based on prediction statistics
        threshold = max(0.05, mean_pred * 1.5)
        print(f"Applied threshold: {threshold:.6f}")
        
        binary_mask = (pred_mask > threshold).astype(np.uint8)
        
        # Morphological enhancement to connect fragmented tumor regions
        kernel = np.ones((5, 5), np.uint8)
        binary_mask = cv2.morphologyEx(binary_mask, cv2.MORPH_CLOSE, kernel)
        binary_mask = cv2.morphologyEx(binary_mask, cv2.MORPH_OPEN, kernel)
        
        # Count tumor pixels for debug
        tumor_pixels = np.sum(binary_mask)
        print(f"Tumor pixel count: {tumor_pixels}")
        
        return binary_mask, {
            "max_pred": max_pred,
            "mean_pred": mean_pred,
            "threshold": threshold,
            "tumor_pixels": int(tumor_pixels)
        }

# ----- Visualize Result and Perform Analysis -----
def visualize_result(original_img, mask, pred_diagnostics):
    """
    Visualize the tumor detection result with bounding boxes and perform comprehensive medical analysis.
    
    Args:
        original_img: Original image (BGR format)
        mask: Binary tumor mask
        pred_diagnostics: Dictionary with prediction statistics
        
    Returns:
        tuple: (result_image, analysis_results_dict)
    """
    original_img_rgb = cv2.cvtColor(original_img, cv2.COLOR_BGR2RGB)
    mask_resized = cv2.resize(mask, (original_img.shape[1], original_img.shape[0]))
    
    # Calculate confidence score based on max prediction value
    confidence = float(pred_diagnostics["max_pred"] * 100)
    
    # Perform analysis
    area_percent = calculate_tumor_area(mask_resized)
    severity = calculate_severity(area_percent)
    location = detect_hemisphere(mask_resized)
    bbox_info = get_tumor_bbox(mask_resized)
    
    color_img = original_img_rgb.copy()
    
    # Improved detection logic: tumor is detected if it has meaningful pixels
    # Fallback: consider detected if tumor_pixels > 10 or area_percent > 0.05
    tumor_detected = (pred_diagnostics["tumor_pixels"] > 10) or (area_percent > 0.05)
    
    if tumor_detected:
        contours, _ = cv2.findContours(mask_resized, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for cnt in contours:
            # Lowered threshold to capture small tumors
            if cv2.contourArea(cnt) > 3:
                x, y, w, h = cv2.boundingRect(cnt)
                cv2.rectangle(color_img, (x, y), (x + w, y + h), (0, 255, 0), 2)
                cv2.putText(color_img, "Tumor", (x, y - 10), cv2.FONT_HERSHEY_SIMPLEX,
                            0.6, (0, 255, 0), 2)
    
    # Create comprehensive analysis results dictionary
    analysis_results = {
        "detected": tumor_detected,
        "diagnosis": "Tumor Detected" if tumor_detected else "Normal",
        "tumor_area_pixels": pred_diagnostics["tumor_pixels"],
        "area_percent": area_percent,
        "severity": severity,
        "location": location,
        "bbox_size": bbox_info["formatted"],
        "bbox_info": bbox_info,
        "confidence": round(confidence, 2),
        "max_prediction": round(pred_diagnostics["max_pred"], 6),
        "mean_prediction": round(pred_diagnostics["mean_pred"], 6),
        "threshold_applied": round(pred_diagnostics["threshold"], 6)
    }
    
    return color_img, analysis_results

# ----- GUI Functions -----
def select_image():
    global selected_file
    file_path = filedialog.askopenfilename(filetypes=[("Image Files", "*.jpg *.png *.jpeg")])
    if file_path:
        selected_file = file_path
        img = Image.open(file_path)
        
        # Calculate thumbnail size while maintaining aspect ratio
        img.thumbnail((380, 360), Image.Resampling.LANCZOS)
        img_tk = ImageTk.PhotoImage(img)
        
        image_label.config(image=img_tk, bg="#e6f2ff")
        image_label.image = img_tk
        
        # Update status bar
        status_label.config(text="Image loaded successfully. Click 'Run Detection' to analyze.", 
                           fg="#2e8b57")

def run_detection():
    global last_result_img, last_analysis_results
    if not selected_file:
        messagebox.showerror("Error", "Please select an MRI image first.")
        return

    # Update status bar to show processing
    status_label.config(text="Running detection... Please wait.", fg="#ff8533")
    root.update()

    try:
        original_img, tensor_img = preprocess_image(selected_file)
        mask, pred_diagnostics = predict_mask(tensor_img)
        result_img_np, analysis_results = visualize_result(original_img, mask, pred_diagnostics)

        last_result_img = Image.fromarray(result_img_np)
        last_analysis_results = analysis_results

        # Display result image
        display_img = last_result_img.copy()
        display_img.thumbnail((380, 360), Image.Resampling.LANCZOS)
        img_tk = ImageTk.PhotoImage(display_img)
        image_label.config(image=img_tk, bg="#e6f2ff")
        image_label.image = img_tk

        # Update all result labels with analysis results
        diagnosis_value_label.config(text=analysis_results['diagnosis'], 
                                     fg="#2e8b57" if analysis_results['detected'] else "#d32f2f")
        area_value_label.config(text=f"{analysis_results['area_percent']}%")
        severity_value_label.config(text=analysis_results['severity'])
        location_value_label.config(text=analysis_results['location'])
        confidence_value_label.config(text=f"{analysis_results['confidence']}%")
        size_value_label.config(text=analysis_results['bbox_size'])

        # Update status bar with success message
        if analysis_results['detected']:
            status_label.config(text="✓ Tumor detected successfully! Analyze results above or save report.", 
                               fg="#2e8b57")
        else:
            status_label.config(text="✓ Analysis complete. No tumor detected in this image.", 
                               fg="#003366")

    except Exception as e:
        messagebox.showerror("Error", f"Detection failed: {str(e)}")
        status_label.config(text="Error during detection. Please try again.", fg="#d32f2f")

def save_report():
    if last_result_img is None or last_analysis_results is None:
        messagebox.showerror("Error", "No detection result to save. Please run detection first.")
        return

    name = name_entry.get().strip()
    age = age_entry.get().strip()
    gender = gender_var.get()
    doctor = doctor_entry.get().strip()

    if not all([name, age, gender, doctor]):
        messagebox.showerror("Error", "Please fill all patient details before saving.")
        return

    save_path = filedialog.asksaveasfilename(defaultextension=".pdf",
                                             filetypes=[("PDF Files", "*.pdf")])
    if not save_path:
        return

    try:
        # Update status during save
        status_label.config(text="Generating PDF report... Please wait.", fg="#ff8533")
        root.update()

        temp_img_path = "temp_result.png"
        last_result_img.save(temp_img_path)

        doc = SimpleDocTemplate(save_path, pagesize=A4)
        styles = getSampleStyleSheet()
        elements = []

        # Title
        elements.append(Paragraph("Brain Tumor Detection Report", styles['Title']))
        elements.append(Spacer(1, 12))

        # Patient Information Section
        elements.append(Paragraph("Patient Information", styles['Heading2']))
        patient_data = [
            ["Patient Name:", name],
            ["Age:", age],
            ["Gender:", gender],
            ["Doctor:", doctor],
            ["Date:", datetime.now().strftime('%Y-%m-%d %H:%M:%S')]
        ]
        patient_table = Table(patient_data, colWidths=[200, 250])
        patient_table.setStyle(TableStyle([
            ('BACKGROUND', (0, 0), (0, -1), colors.lightgrey),
            ('TEXTCOLOR', (0, 0), (-1, -1), colors.black),
            ('ALIGN', (0, 0), (-1, -1), 'LEFT'),
            ('FONTNAME', (0, 0), (0, -1), 'Helvetica-Bold'),
            ('FONTSIZE', (0, 0), (-1, -1), 10),
            ('BOTTOMPADDING', (0, 0), (-1, -1), 8),
            ('GRID', (0, 0), (-1, -1), 1, colors.grey)
        ]))
        elements.append(patient_table)
        elements.append(Spacer(1, 12))

        # Medical Analysis Section
        elements.append(Paragraph("Medical Analysis Results", styles['Heading2']))
        analysis_data = [
            ["Diagnosis Result:", last_analysis_results['diagnosis']],
            ["Tumor Area:", f"{last_analysis_results['area_percent']}%"],
            ["Tumor Area (Pixels):", str(last_analysis_results['tumor_area_pixels'])],
            ["Tumor Severity:", last_analysis_results['severity']],
            ["Tumor Location:", last_analysis_results['location']],
            ["Tumor Bounding Box Size:", last_analysis_results['bbox_size']],
            ["Detection Confidence:", f"{last_analysis_results['confidence']}%"]
        ]
        analysis_table = Table(analysis_data, colWidths=[200, 250])
        analysis_table.setStyle(TableStyle([
            ('BACKGROUND', (0, 0), (0, -1), colors.lightblue),
            ('TEXTCOLOR', (0, 0), (-1, -1), colors.black),
            ('ALIGN', (0, 0), (-1, -1), 'LEFT'),
            ('FONTNAME', (0, 0), (0, -1), 'Helvetica-Bold'),
            ('FONTSIZE', (0, 0), (-1, -1), 10),
            ('BOTTOMPADDING', (0, 0), (-1, -1), 8),
            ('GRID', (0, 0), (-1, -1), 1, colors.grey)
        ]))
        elements.append(analysis_table)
        elements.append(Spacer(1, 12))

        # Technical Details Section
        elements.append(Paragraph("Model Analysis Details", styles['Heading2']))
        tech_data = [
            ["Max Prediction Value:", f"{last_analysis_results['max_prediction']}"],
            ["Mean Prediction Value:", f"{last_analysis_results['mean_prediction']}"],
            ["Threshold Applied:", f"{last_analysis_results['threshold_applied']}"]
        ]
        tech_table = Table(tech_data, colWidths=[200, 250])
        tech_table.setStyle(TableStyle([
            ('BACKGROUND', (0, 0), (0, -1), colors.lightyellow),
            ('TEXTCOLOR', (0, 0), (-1, -1), colors.black),
            ('ALIGN', (0, 0), (-1, -1), 'LEFT'),
            ('FONTNAME', (0, 0), (0, -1), 'Helvetica-Bold'),
            ('FONTSIZE', (0, 0), (-1, -1), 9),
            ('BOTTOMPADDING', (0, 0), (-1, -1), 8),
            ('GRID', (0, 0), (-1, -1), 1, colors.grey)
        ]))
        elements.append(tech_table)
        elements.append(Spacer(1, 12))

        # MRI Image with Segmentation
        elements.append(Paragraph("MRI Image with Tumor Segmentation", styles['Heading2']))
        elements.append(RLImage(temp_img_path, width=400, height=400))

        doc.build(elements)
        os.remove(temp_img_path)

        # Update status with success
        status_label.config(text=f"✓ Report saved successfully: {save_path}", fg="#2e8b57")
        messagebox.showinfo("Success", f"Report saved successfully!\n\nLocation: {save_path}")

    except Exception as e:
        messagebox.showerror("Error", f"Failed to save report: {str(e)}")
        status_label.config(text="Error saving report. Please try again.", fg="#d32f2f")

# ----- Tkinter App Layout - Modern Dashboard Design -----
root = Tk()
root.title("Brain Tumor Detection System")
root.geometry("1200x800")
root.configure(bg="#f4f8fb")

# Configure grid weights for responsive layout
root.grid_rowconfigure(1, weight=1)
root.grid_columnconfigure(0, weight=1)

# ===== TOP SECTION: HEADER =====
header_frame = Frame(root, bg="#003366", height=60)
header_frame.pack(fill="x", side="top")
header_frame.pack_propagate(False)

header_label = Label(header_frame, text="Brain Tumor Detection System", 
                     font=("Arial", 24, "bold"), bg="#003366", fg="white")
header_label.pack(pady=10)

# ===== MAIN CONTENT AREA =====
main_frame = Frame(root, bg="#f4f8fb")
main_frame.pack(fill="both", expand=True, padx=10, pady=10)

# Configure grid for main content
main_frame.grid_rowconfigure(0, weight=0)  # Results panel
main_frame.grid_rowconfigure(1, weight=1)  # Middle content (left and right)
main_frame.grid_columnconfigure(0, weight=1)  # Left panel
main_frame.grid_columnconfigure(1, weight=1)  # Right panel

# ===== TUMOR ANALYSIS RESULTS PANEL (Top) =====
results_frame = LabelFrame(main_frame, text="Tumor Analysis Results", 
                           font=("Arial", 12, "bold"), bg="#e6f2ff", 
                           fg="#003366", padx=15, pady=10, relief="ridge", bd=2)
results_frame.grid(row=0, column=0, columnspan=2, sticky="ew", pady=(0, 10))

# Results grid
results_frame.grid_columnconfigure(0, weight=1)
results_frame.grid_columnconfigure(1, weight=1)
results_frame.grid_columnconfigure(2, weight=1)
results_frame.grid_columnconfigure(3, weight=1)

# Diagnosis Result
diagnosis_label_title = Label(results_frame, text="Diagnosis:", font=("Arial", 11, "bold"), 
                             bg="#e6f2ff", fg="#003366")
diagnosis_label_title.grid(row=0, column=0, sticky="w", padx=5, pady=5)
diagnosis_value_label = Label(results_frame, text="Waiting for MRI image", 
                             font=("Arial", 11), bg="#e6f2ff", fg="#000000")
diagnosis_value_label.grid(row=0, column=1, sticky="w", padx=5, pady=5)

# Tumor Area
area_label_title = Label(results_frame, text="Tumor Area:", font=("Arial", 11, "bold"), 
                        bg="#e6f2ff", fg="#003366")
area_label_title.grid(row=0, column=2, sticky="w", padx=5, pady=5)
area_value_label = Label(results_frame, text="N/A", font=("Arial", 11), 
                        bg="#e6f2ff", fg="#000000")
area_value_label.grid(row=0, column=3, sticky="w", padx=5, pady=5)

# Severity
severity_label_title = Label(results_frame, text="Severity:", font=("Arial", 11, "bold"), 
                            bg="#e6f2ff", fg="#003366")
severity_label_title.grid(row=1, column=0, sticky="w", padx=5, pady=5)
severity_value_label = Label(results_frame, text="N/A", font=("Arial", 11), 
                            bg="#e6f2ff", fg="#000000")
severity_value_label.grid(row=1, column=1, sticky="w", padx=5, pady=5)

# Location
location_label_title = Label(results_frame, text="Location:", font=("Arial", 11, "bold"), 
                            bg="#e6f2ff", fg="#003366")
location_label_title.grid(row=1, column=2, sticky="w", padx=5, pady=5)
location_value_label = Label(results_frame, text="N/A", font=("Arial", 11), 
                            bg="#e6f2ff", fg="#000000")
location_value_label.grid(row=1, column=3, sticky="w", padx=5, pady=5)

# Confidence
confidence_label_title = Label(results_frame, text="Confidence:", font=("Arial", 11, "bold"), 
                              bg="#e6f2ff", fg="#003366")
confidence_label_title.grid(row=2, column=0, sticky="w", padx=5, pady=5)
confidence_value_label = Label(results_frame, text="N/A", font=("Arial", 11), 
                              bg="#e6f2ff", fg="#000000")
confidence_value_label.grid(row=2, column=1, sticky="w", padx=5, pady=5)

# Tumor Size
size_label_title = Label(results_frame, text="Tumor Size:", font=("Arial", 11, "bold"), 
                        bg="#e6f2ff", fg="#003366")
size_label_title.grid(row=2, column=2, sticky="w", padx=5, pady=5)
size_value_label = Label(results_frame, text="N/A", font=("Arial", 11), 
                        bg="#e6f2ff", fg="#000000")
size_value_label.grid(row=2, column=3, sticky="w", padx=5, pady=5)

# ===== LEFT PANEL: PATIENT DETAILS FORM =====
left_panel = LabelFrame(main_frame, text="Patient Information", 
                        font=("Arial", 12, "bold"), bg="#ffffff", 
                        fg="#003366", padx=15, pady=15, relief="ridge", bd=2)
left_panel.grid(row=1, column=0, sticky="nsew", padx=(0, 5))
left_panel.grid_propagate(True)

# Patient Name
name_title = Label(left_panel, text="Full Name:", font=("Arial", 11, "bold"), 
                   bg="#ffffff", fg="#003366")
name_title.pack(anchor="w", pady=(5, 2))
name_entry = Entry(left_panel, font=("Arial", 10), width=25, bd=1, relief="solid")
name_entry.pack(fill="x", pady=(0, 10))

# Age
age_title = Label(left_panel, text="Age:", font=("Arial", 11, "bold"), 
                  bg="#ffffff", fg="#003366")
age_title.pack(anchor="w", pady=(5, 2))
age_entry = Entry(left_panel, font=("Arial", 10), width=25, bd=1, relief="solid")
age_entry.pack(fill="x", pady=(0, 10))

# Gender
gender_title = Label(left_panel, text="Gender:", font=("Arial", 11, "bold"), 
                     bg="#ffffff", fg="#003366")
gender_title.pack(anchor="w", pady=(5, 5))

gender_var = StringVar()
gender_frame = Frame(left_panel, bg="#ffffff")
gender_frame.pack(fill="x", pady=(0, 10))

Radiobutton(gender_frame, text="Male", variable=gender_var, value="Male", 
            font=("Arial", 10), bg="#ffffff", activebackground="#e6f2ff").pack(side="left", padx=5)
Radiobutton(gender_frame, text="Female", variable=gender_var, value="Female", 
            font=("Arial", 10), bg="#ffffff", activebackground="#e6f2ff").pack(side="left", padx=5)

# Doctor
doctor_title = Label(left_panel, text="Doctor Name:", font=("Arial", 11, "bold"), 
                     bg="#ffffff", fg="#003366")
doctor_title.pack(anchor="w", pady=(5, 2))
doctor_entry = Entry(left_panel, font=("Arial", 10), width=25, bd=1, relief="solid")
doctor_entry.pack(fill="x", pady=(0, 10))

# ===== RIGHT PANEL: MRI IMAGE PREVIEW =====
right_panel = LabelFrame(main_frame, text="MRI Image Preview", 
                         font=("Arial", 12, "bold"), bg="#ffffff", 
                         fg="#003366", padx=10, pady=10, relief="ridge", bd=2)
right_panel.grid(row=1, column=1, sticky="nsew", padx=(5, 0))

# Image label with background color
image_label = Label(right_panel, bg="#e6f2ff", width=40, height=20, 
                    relief="sunken", bd=2)
image_label.pack(fill="both", expand=True)

# ===== BOTTOM SECTION: BUTTONS AND STATUS BAR =====
bottom_frame = Frame(root, bg="#f4f8fb")
bottom_frame.pack(fill="x", padx=10, pady=10)

# Buttons frame
buttons_frame = Frame(bottom_frame, bg="#f4f8fb")
buttons_frame.pack(fill="x", pady=(0, 10))

def styled_button(master, text, command, bg_color, fg_color):
    """Create a styled button with padding and hover effects."""
    btn = Button(master, text=text, command=command, font=("Arial", 11, "bold"),
                 bg=bg_color, fg=fg_color, padx=20, pady=10,
                 activebackground="#1a5c3a", activeforeground="white",
                 relief="raised", bd=2, cursor="hand2")
    return btn

# Load Image button
load_btn = styled_button(buttons_frame, "Load Image", select_image, "#2e8b57", "white")
load_btn.pack(side="left", padx=10, expand=True)

# Run Detection button
detect_btn = styled_button(buttons_frame, "Run Detection", run_detection, "#ff8533", "white")
detect_btn.pack(side="left", padx=10, expand=True)

# Save PDF Report button
save_btn = styled_button(buttons_frame, "Save PDF Report", save_report, "#1f618d", "white")
save_btn.pack(side="left", padx=10, expand=True)

# Status bar
status_label = Label(bottom_frame, text="Waiting for MRI image", 
                     font=("Arial", 10), bg="#e6f2ff", fg="#003366",
                     relief="sunken", bd=1, anchor="w", padx=10, pady=5)
status_label.pack(fill="x")

# ===== START APPLICATION =====
root.mainloop()
