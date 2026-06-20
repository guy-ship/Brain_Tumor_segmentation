"""
Improved Brain Tumor Detection GUI
- Uses confidence-based prediction
- Shows uncertainty warnings
- Implements false positive reduction strategies
- Professional medical reporting
"""

import os
import cv2
import torch
import numpy as np
from datetime import datetime
from pathlib import Path
from tkinter import Tk, Button, filedialog, Label, Frame, messagebox, Entry, StringVar, Radiobutton, LabelFrame, Scale, HORIZONTAL
from PIL import Image, ImageTk
from reportlab.lib.pagesizes import A4
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Image as RLImage, Table, TableStyle, PageBreak
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib import colors

from improved_predict import ImprovedPredictor


# =============================================================================
# CONFIGURATION
# =============================================================================

# Path to trained model
MODEL_PATH = r'./training_results/best_model.pt'

# Confidence threshold for tumor detection (adjustable)
DEFAULT_CONFIDENCE_THRESHOLD = 0.65  # 0.5-0.7 recommended for medical use

# Device
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Global variables
selected_file = None
last_result_img = None
last_analysis_results = None
predictor = None
current_confidence_threshold = DEFAULT_CONFIDENCE_THRESHOLD


# =============================================================================
# LOAD MODEL
# =============================================================================

def load_model():
    """Load the prediction model"""
    global predictor
    
    if not os.path.exists(MODEL_PATH):
        messagebox.showerror(
            "Error",
            f"Model file not found at:\n{MODEL_PATH}\n\n"
            "Please train a model first using improved_train.py"
        )
        return False
    
    try:
        predictor = ImprovedPredictor(
            MODEL_PATH,
            device=str(DEVICE),
            confidence_threshold=current_confidence_threshold
        )
        print(f"✓ Model loaded from {MODEL_PATH}")
        return True
    except Exception as e:
        messagebox.showerror("Error", f"Failed to load model:\n{str(e)}")
        return False


# =============================================================================
# ANALYSIS FUNCTIONS
# =============================================================================

def run_detection():
    """Run tumor detection on selected image"""
    global selected_file, last_result_img, last_analysis_results, predictor
    
    if not selected_file:
        messagebox.showerror("Error", "Please select an MRI image first.")
        return
    
    if predictor is None:
        if not load_model():
            return
    
    # Update status
    status_label.config(
        text="Running detection... Please wait.",
        fg="#ff8533"
    )
    root.update()
    
    try:
        # Make prediction
        results = predictor.predict(selected_file)
        
        # Store results
        last_analysis_results = results
        
        # Update predictor threshold if changed
        predictor.confidence_threshold = current_confidence_threshold
        
        # Read and display original image
        image = Image.open(selected_file)
        image.thumbnail((380, 360), Image.Resampling.LANCZOS)
        img_tk = ImageTk.PhotoImage(image)
        
        image_label.config(image=img_tk, bg="#e6f2ff")
        image_label.image = img_tk
        
        # Update result labels
        class_name = results['class_name']
        confidence = results['confidence_score']
        
        # Display results
        diagnosis_value_label.config(
            text=class_name,
            fg="#d32f2f" if class_name == "Tumor" else "#2e8b57"
        )
        
        confidence_value_label.config(
            text=f"{confidence:.1%}"
        )
        
        prob_tumor_label.config(
            text=f"{results['confidence_tumor']:.1%}"
        )
        
        prob_normal_label.config(
            text=f"{results['confidence_normal']:.1%}"
        )
        
        margin_label.config(
            text=f"{results['decision_margin']:.1%}"
        )
        
        # Show uncertainty warning if applicable
        if results.get('uncertain'):
            uncertainty_text = f"⚠ UNCERTAIN: {results['uncertainty_reason']}"
            uncertainty_value_label.config(
                text=uncertainty_text,
                fg="#ff8533"
            )
        else:
            uncertainty_value_label.config(
                text="✓ Confident prediction",
                fg="#2e8b57"
            )
        
        # Update status
        if class_name == "Tumor":
            status_text = f"✓ Tumor detected with {confidence:.1%} confidence."
            if results.get('uncertain'):
                status_text += " ⚠ BUT UNCERTAIN - Manual review recommended."
            status_label.config(text=status_text, fg="#d32f2f")
        else:
            status_text = f"✓ Normal scan with {confidence:.1%} confidence."
            if results.get('uncertain'):
                status_text += " ⚠ But uncertain - Consider human review."
            status_label.config(text=status_text, fg="#2e8b57")
        
    except Exception as e:
        messagebox.showerror("Error", f"Detection failed:\n{str(e)}")
        status_label.config(
            text="Error during detection. Please try again.",
            fg="#d32f2f"
        )


def on_threshold_change(value):
    """Handle confidence threshold slider change"""
    global current_confidence_threshold
    
    current_confidence_threshold = float(value) / 100.0
    threshold_display.config(
        text=f"Confidence Threshold: {current_confidence_threshold:.0%}"
    )
    
    # Show explanation
    if current_confidence_threshold < 0.5:
        threshold_info.config(
            text="⚠ Low threshold - More sensitive (more tumors detected, more false positives)",
            fg="#ff8533"
        )
    elif current_confidence_threshold < 0.65:
        threshold_info.config(
            text="Balanced threshold - Good for general use",
            fg="#2e8b57"
        )
    else:
        threshold_info.config(
            text="⚠ High threshold - More conservative (fewer false positives, may miss some tumors)",
            fg="#003366"
        )


# =============================================================================
# GUI FUNCTIONS
# =============================================================================

def select_image():
    """Select image file"""
    global selected_file
    
    file_path = filedialog.askopenfilename(
        filetypes=[("Image Files", "*.jpg *.png *.jpeg *.bmp")]
    )
    
    if file_path:
        selected_file = file_path
        
        try:
            img = Image.open(file_path)
            img.thumbnail((380, 360), Image.Resampling.LANCZOS)
            img_tk = ImageTk.PhotoImage(img)
            
            image_label.config(image=img_tk, bg="#e6f2ff")
            image_label.image = img_tk
            
            status_label.config(
                text="Image loaded. Click 'Run Detection' to analyze.",
                fg="#2e8b57"
            )
        except Exception as e:
            messagebox.showerror("Error", f"Cannot load image:\n{str(e)}")
            status_label.config(text="Error loading image.", fg="#d32f2f")


def save_report():
    """Save professional medical report"""
    global last_result_img, last_analysis_results
    
    if last_analysis_results is None:
        messagebox.showerror(
            "Error",
            "No detection result to save. Please run detection first."
        )
        return
    
    # Get patient information
    name = name_entry.get().strip()
    age = age_entry.get().strip()
    gender = gender_var.get()
    doctor = doctor_entry.get().strip()
    
    if not all([name, age, gender, doctor]):
        messagebox.showerror(
            "Error",
            "Please fill all patient details before saving."
        )
        return
    
    # Ask for save location
    save_path = filedialog.asksaveasfilename(
        defaultextension=".pdf",
        filetypes=[("PDF Files", "*.pdf")]
    )
    
    if not save_path:
        return
    
    try:
        status_label.config(
            text="Generating PDF report... Please wait.",
            fg="#ff8533"
        )
        root.update()
        
        # Save image temporarily
        temp_img_path = "temp_result.png"
        if selected_file:
            img = cv2.imread(selected_file)
            cv2.imwrite(temp_img_path, img)
        
        # Create PDF
        doc = SimpleDocTemplate(save_path, pagesize=A4)
        styles = getSampleStyleSheet()
        elements = []
        
        # Custom styles
        title_style = ParagraphStyle(
            'CustomTitle',
            parent=styles['Heading1'],
            fontSize=24,
            textColor=colors.HexColor('#003366'),
            spaceAfter=20,
            alignment=1  # Center
        )
        
        heading_style = ParagraphStyle(
            'CustomHeading',
            parent=styles['Heading2'],
            fontSize=14,
            textColor=colors.HexColor('#003366'),
            spaceAfter=12,
            spaceBefore=12
        )
        
        # Title
        elements.append(Paragraph("BRAIN TUMOR DETECTION REPORT", title_style))
        elements.append(Paragraph(f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}", 
                                 styles['Normal']))
        elements.append(Spacer(1, 12))
        
        # ===== PATIENT INFORMATION =====
        elements.append(Paragraph("PATIENT INFORMATION", heading_style))
        patient_data = [
            ["Patient Name:", name],
            ["Age:", age],
            ["Gender:", gender],
            ["Doctor:", doctor],
            ["Report Date:", datetime.now().strftime('%Y-%m-%d %H:%M:%S')]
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
        elements.append(Spacer(1, 16))
        
        # ===== DETECTION RESULTS =====
        elements.append(Paragraph("DETECTION RESULTS", heading_style))
        
        results = last_analysis_results
        diagnosis = results['class_name']
        confidence = results['confidence_score']
        
        # Color based on result
        diagnosis_color = colors.red if diagnosis == "Tumor" else colors.green
        diagnosis_style = ParagraphStyle(
            'DiagnosisStyle',
            parent=styles['Normal'],
            fontSize=14,
            textColor=diagnosis_color,
            fontName='Helvetica-Bold'
        )
        
        elements.append(Paragraph(f"Diagnosis: {diagnosis}", diagnosis_style))
        elements.append(Spacer(1, 6))
        
        # Results table
        results_data = [
            ["Metric", "Value"],
            ["Detection Result", diagnosis],
            ["Confidence Score", f"{confidence:.2%}"],
            ["Tumor Probability", f"{results['confidence_tumor']:.2%}"],
            ["Normal Probability", f"{results['confidence_normal']:.2%}"],
            ["Decision Margin", f"{results['decision_margin']:.2%}"],
        ]
        
        if results.get('uncertain'):
            results_data.append(["Status", "⚠ UNCERTAIN (Manual Review Recommended)"])
        else:
            results_data.append(["Status", "✓ Confident Prediction"])
        
        results_table = Table(results_data, colWidths=[200, 250])
        results_table.setStyle(TableStyle([
            ('BACKGROUND', (0, 0), (-1, 0), colors.lightblue),
            ('TEXTCOLOR', (0, 0), (-1, -1), colors.black),
            ('ALIGN', (0, 0), (-1, -1), 'LEFT'),
            ('FONTNAME', (0, 0), (-1, 0), 'Helvetica-Bold'),
            ('FONTSIZE', (0, 0), (-1, -1), 10),
            ('BOTTOMPADDING', (0, 0), (-1, -1), 8),
            ('GRID', (0, 0), (-1, -1), 1, colors.grey)
        ]))
        elements.append(results_table)
        elements.append(Spacer(1, 16))
        
        # ===== CLINICAL NOTE =====
        elements.append(Paragraph("CLINICAL INTERPRETATION", heading_style))
        
        if diagnosis == "Tumor":
            clinical_note = (
                f"The AI model detected a brain tumor with {confidence:.1%} confidence. "
                f"<b>This result requires immediate clinical correlation and should be "
                f"reviewed by a qualified radiologist.</b> The model confidence should inform but not replace "
                f"professional medical judgment."
            )
        else:
            clinical_note = (
                f"The AI model detected a normal brain scan with {confidence:.1%} confidence. "
                f"However, <b>no AI system is 100% accurate</b>. If clinical symptoms suggest "
                f"a tumor, further investigation by a qualified radiologist is recommended."
            )
        
        elements.append(Paragraph(clinical_note, styles['Normal']))
        elements.append(Spacer(1, 12))
        
        # ===== DISCLAIMER =====
        disclaimer_style = ParagraphStyle(
            'Disclaimer',
            parent=styles['Normal'],
            fontSize=9,
            textColor=colors.red,
            borderPadding=10,
            borderColor=colors.red,
            borderWidth=1
        )
        
        disclaimer = (
            "<b>DISCLAIMER:</b> This report is generated by an AI model and should not be used as a "
            "definitive diagnosis. Always consult with qualified medical professionals. The AI model "
            "for brain tumor detection has inherent limitations and errors. This tool is meant to assist, "
            "not replace, professional medical judgment."
        )
        
        elements.append(Paragraph(disclaimer, disclaimer_style))
        elements.append(Spacer(1, 12))
        
        # ===== INPUT IMAGE (if available) =====
        if os.path.exists(temp_img_path):
            elements.append(PageBreak())
            elements.append(Paragraph("INPUT IMAGE", heading_style))
            image = RLImage(temp_img_path, width=400, height=300)
            elements.append(image)
        
        # Build PDF
        doc.build(elements)
        
        # Clean up temp file
        if os.path.exists(temp_img_path):
            os.remove(temp_img_path)
        
        status_label.config(
            text=f"✓ Report saved successfully: {save_path}",
            fg="#2e8b57"
        )
        messagebox.showinfo(
            "Success",
            f"Report saved successfully!\n\nLocation: {save_path}"
        )
        
    except Exception as e:
        messagebox.showerror("Error", f"Failed to save report:\n{str(e)}")
        status_label.config(
            text="Error saving report. Please try again.",
            fg="#d32f2f"
        )


# =============================================================================
# MAIN GUI SETUP
# =============================================================================

root = Tk()
root.title("Improved Brain Tumor Detection System")
root.geometry("1400x900")
root.configure(bg="#f4f8fb")

root.grid_rowconfigure(1, weight=1)
root.grid_columnconfigure(0, weight=1)

# ===== HEADER =====
header_frame = Frame(root, bg="#003366", height=70)
header_frame.pack(fill="x", side="top")
header_frame.pack_propagate(False)

header_label = Label(
    header_frame,
    text="Improved Brain Tumor Detection System\nWith Confidence-Based Prediction",
    font=("Arial", 18, "bold"),
    bg="#003366",
    fg="white"
)
header_label.pack(pady=10)

# ===== MAIN CONTENT =====
main_frame = Frame(root, bg="#f4f8fb")
main_frame.pack(fill="both", expand=True, padx=10, pady=10)

main_frame.grid_rowconfigure(0, weight=0)
main_frame.grid_rowconfigure(1, weight=1)
main_frame.grid_columnconfigure(0, weight=1)
main_frame.grid_columnconfigure(1, weight=1)

# ===== ANALYSIS RESULTS PANEL (Top) =====
results_frame = LabelFrame(
    main_frame,
    text="Detection Results",
    font=("Arial", 12, "bold"),
    bg="#e6f2ff",
    fg="#003366",
    padx=15,
    pady=10,
    relief="ridge",
    bd=2
)
results_frame.grid(row=0, column=0, columnspan=2, sticky="ew", pady=(0, 10))

results_frame.grid_columnconfigure(0, weight=1)
results_frame.grid_columnconfigure(1, weight=1)
results_frame.grid_columnconfigure(2, weight=1)
results_frame.grid_columnconfigure(3, weight=1)

# Diagnosis
Label(results_frame, text="Diagnosis:", font=("Arial", 11, "bold"), bg="#e6f2ff", fg="#003366").grid(row=0, column=0, sticky="w", padx=5, pady=5)
diagnosis_value_label = Label(results_frame, text="Waiting...", font=("Arial", 11), bg="#e6f2ff", fg="#000000")
diagnosis_value_label.grid(row=0, column=1, sticky="w", padx=5, pady=5)

# Confidence
Label(results_frame, text="Confidence:", font=("Arial", 11, "bold"), bg="#e6f2ff", fg="#003366").grid(row=0, column=2, sticky="w", padx=5, pady=5)
confidence_value_label = Label(results_frame, text="N/A", font=("Arial", 11), bg="#e6f2ff", fg="#000000")
confidence_value_label.grid(row=0, column=3, sticky="w", padx=5, pady=5)

# Uncertainty
Label(results_frame, text="Status:", font=("Arial", 11, "bold"), bg="#e6f2ff", fg="#003366").grid(row=1, column=0, sticky="w", padx=5, pady=5)
uncertainty_value_label = Label(results_frame, text="N/A", font=("Arial", 11), bg="#e6f2ff", fg="#000000")
uncertainty_value_label.grid(row=1, column=1, sticky="w", padx=5, pady=5)

# Prob Tumor
Label(results_frame, text="P(Tumor):", font=("Arial", 11, "bold"), bg="#e6f2ff", fg="#003366").grid(row=1, column=2, sticky="w", padx=5, pady=5)
prob_tumor_label = Label(results_frame, text="N/A", font=("Arial", 11), bg="#e6f2ff", fg="#d32f2f")
prob_tumor_label.grid(row=1, column=3, sticky="w", padx=5, pady=5)

# Prob Normal
Label(results_frame, text="P(Normal):", font=("Arial", 11, "bold"), bg="#e6f2ff", fg="#003366").grid(row=2, column=0, sticky="w", padx=5, pady=5)
prob_normal_label = Label(results_frame, text="N/A", font=("Arial", 11), bg="#e6f2ff", fg="#2e8b57")
prob_normal_label.grid(row=2, column=1, sticky="w", padx=5, pady=5)

# Decision Margin
Label(results_frame, text="Decision Margin:", font=("Arial", 11, "bold"), bg="#e6f2ff", fg="#003366").grid(row=2, column=2, sticky="w", padx=5, pady=5)
margin_label = Label(results_frame, text="N/A", font=("Arial", 11), bg="#e6f2ff", fg="#000000")
margin_label.grid(row=2, column=3, sticky="w", padx=5, pady=5)

# ===== THRESHOLD CONTROL =====
threshold_frame = LabelFrame(
    main_frame,
    text="Confidence Threshold Control",
    font=("Arial", 11, "bold"),
    bg="#fff0e6",
    fg="#ff8533",
    padx=15,
    pady=10,
    relief="ridge",
    bd=2
)
threshold_frame.grid(row=1, column=0, columnspan=2, sticky="ew", padx=(0, 0), pady=(0, 10))

threshold_frame.grid_columnconfigure(0, weight=1)

threshold_display = Label(threshold_frame, text=f"Confidence Threshold: {DEFAULT_CONFIDENCE_THRESHOLD:.0%}", font=("Arial", 10, "bold"), bg="#fff0e6", fg="#003366")
threshold_display.pack(anchor="w", pady=(0, 10))

slider = Scale(
    threshold_frame,
    from_=40,
    to=90,
    orient=HORIZONTAL,
    command=on_threshold_change,
    bg="#fff5e6",
    fg="#ff8533",
    length=400
)
slider.set(int(DEFAULT_CONFIDENCE_THRESHOLD * 100))
slider.pack(anchor="w", fill="x", padx=(0, 10))

threshold_info = Label(threshold_frame, text="", font=("Arial", 9), bg="#fff0e6", fg="#ff8533", wraplength=400, justify="left")
threshold_info.pack(anchor="w", pady=(5, 0))
on_threshold_change(int(DEFAULT_CONFIDENCE_THRESHOLD * 100))

# ===== LEFT PANEL: PATIENT DETAILS =====
left_panel = LabelFrame(
    main_frame,
    text="Patient Information",
    font=("Arial", 12, "bold"),
    bg="#ffffff",
    fg="#003366",
    padx=15,
    pady=15,
    relief="ridge",
    bd=2
)
left_panel.grid(row=1, column=0, sticky="nsew", padx=(0, 5), pady=(10, 0))
left_panel.grid_propagate(True)

Label(left_panel, text="Full Name:", font=("Arial", 11, "bold"), bg="#ffffff", fg="#003366").pack(anchor="w", pady=(5, 2))
name_entry = Entry(left_panel, font=("Arial", 10), width=25, bd=1, relief="solid")
name_entry.pack(fill="x", pady=(0, 10))

Label(left_panel, text="Age:", font=("Arial", 11, "bold"), bg="#ffffff", fg="#003366").pack(anchor="w", pady=(5, 2))
age_entry = Entry(left_panel, font=("Arial", 10), width=25, bd=1, relief="solid")
age_entry.pack(fill="x", pady=(0, 10))

Label(left_panel, text="Gender:", font=("Arial", 11, "bold"), bg="#ffffff", fg="#003366").pack(anchor="w", pady=(5, 5))

gender_var = StringVar()
gender_frame = Frame(left_panel, bg="#ffffff")
gender_frame.pack(fill="x", pady=(0, 10))

Radiobutton(gender_frame, text="Male", variable=gender_var, value="Male", font=("Arial", 10), bg="#ffffff", activebackground="#e6f2ff").pack(side="left", padx=5)
Radiobutton(gender_frame, text="Female", variable=gender_var, value="Female", font=("Arial", 10), bg="#ffffff", activebackground="#e6f2ff").pack(side="left", padx=5)

Label(left_panel, text="Doctor Name:", font=("Arial", 11, "bold"), bg="#ffffff", fg="#003366").pack(anchor="w", pady=(5, 2))
doctor_entry = Entry(left_panel, font=("Arial", 10), width=25, bd=1, relief="solid")
doctor_entry.pack(fill="x", pady=(0, 10))

# ===== RIGHT PANEL: IMAGE PREVIEW =====
right_panel = LabelFrame(
    main_frame,
    text="MRI Image Preview",
    font=("Arial", 12, "bold"),
    bg="#ffffff",
    fg="#003366",
    padx=10,
    pady=10,
    relief="ridge",
    bd=2
)
right_panel.grid(row=1, column=1, sticky="nsew", padx=(5, 0), pady=(10, 0))

image_label = Label(right_panel, bg="#e6f2ff", width=40, height=20, relief="sunken", bd=2)
image_label.pack(fill="both", expand=True)

# ===== BOTTOM: BUTTONS & STATUS =====
bottom_frame = Frame(root, bg="#f4f8fb")
bottom_frame.pack(fill="x", padx=10, pady=10)

buttons_frame = Frame(bottom_frame, bg="#f4f8fb")
buttons_frame.pack(fill="x", pady=(0, 10))

def styled_button(master, text, command, bg_color, fg_color):
    btn = Button(
        master,
        text=text,
        command=command,
        font=("Arial", 11, "bold"),
        bg=bg_color,
        fg=fg_color,
        padx=20,
        pady=10,
        activebackground="#1a5c3a",
        activeforeground="white",
        relief="raised",
        bd=2,
        cursor="hand2"
    )
    return btn

load_btn = styled_button(buttons_frame, "Load Image", select_image, "#2e8b57", "white")
load_btn.pack(side="left", padx=10, expand=True)

detect_btn = styled_button(buttons_frame, "Run Detection", run_detection, "#ff8533", "white")
detect_btn.pack(side="left", padx=10, expand=True)

save_btn = styled_button(buttons_frame, "Save PDF Report", save_report, "#1f618d", "white")
save_btn.pack(side="left", padx=10, expand=True)

# Status bar
status_label = Label(
    bottom_frame,
    text="Waiting for image. Click 'Load Image' to begin.",
    font=("Arial", 10),
    bg="#e6f2ff",
    fg="#003366",
    relief="sunken",
    bd=1,
    anchor="w",
    padx=10,
    pady=5
)
status_label.pack(fill="x")

# Load model on startup
if not load_model():
    status_label.config(text="⚠ Model not loaded. Please train a model first.", fg="#d32f2f")

# ===== RUN APP =====
root.mainloop()
