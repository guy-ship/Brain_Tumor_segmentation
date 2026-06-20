import os
import cv2
import torch
import numpy as np
from torchvision import transforms
from unet import UNet
import base64
import io
from fastapi import FastAPI, UploadFile, File, Form, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image
from reportlab.lib.pagesizes import A4
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Image as RLImage, Table, TableStyle, KeepTogether
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.lib import colors
from datetime import datetime

import sys

# Compute the base directory based on whether we're running as a PyInstaller bundle
if getattr(sys, 'frozen', False):
    BASE_DIR = sys._MEIPASS
else:
    BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# ----- Configuration -----
MODEL_PATH = os.path.join(BASE_DIR, 'unet.pt')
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
    return round(float(area_percent), 2)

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
    
    # Ignore tiny noise blobs when estimating the tumor bounding box.
    significant_contours = [cnt for cnt in contours if cv2.contourArea(cnt) > 20]
    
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

def normalize_mri_image(img_rgb):
    """
    Normalize MRI intensities closer to the training pipeline.
    """
    img_rgb = img_rgb.astype(np.float32)

    p10 = np.percentile(img_rgb, 10)
    p99 = np.percentile(img_rgb, 99)
    if p99 <= p10:
        p10 = float(np.min(img_rgb))
        p99 = float(np.max(img_rgb))

    if p99 > p10:
        img_rgb = np.clip((img_rgb - p10) / (p99 - p10), 0.0, 1.0)
    else:
        img_rgb = img_rgb / 255.0

    channel_mean = np.mean(img_rgb, axis=(0, 1), keepdims=True)
    channel_std = np.std(img_rgb, axis=(0, 1), keepdims=True)
    channel_std[channel_std < 1e-6] = 1.0

    return (img_rgb - channel_mean) / channel_std

def keep_largest_component(mask):
    """
    Keep only the largest connected region to suppress scattered noise.
    """
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)

    if num_labels <= 1:
        return np.zeros_like(mask), 0

    largest_label = 0
    largest_area = 0

    for label_idx in range(1, num_labels):
        area = int(stats[label_idx, cv2.CC_STAT_AREA])
        if area > largest_area:
            largest_area = area
            largest_label = label_idx

    largest_mask = (labels == largest_label).astype(np.uint8)
    return largest_mask, largest_area

# ----- Preprocess Image -----
def preprocess_image(image_path):
    """
    Preprocess image in a way that better matches the trained U-Net.
    """
    img = cv2.imread(image_path)
    if img is None:
        raise ValueError("Unable to read the selected MRI image.")

    display_img = img.copy()

    # The trained model performs better with the original MRI intensities
    # than with histogram equalization. Keep the original image and
    # normalize its intensity distribution instead.
    model_img = cv2.resize(img, (256, 256), interpolation=cv2.INTER_LINEAR)
    model_img_rgb = cv2.cvtColor(model_img, cv2.COLOR_BGR2RGB)
    model_img_normalized = normalize_mri_image(model_img_rgb)

    tensor_img = torch.from_numpy(model_img_normalized.transpose(2, 0, 1)).unsqueeze(0).float().to(DEVICE)
    return display_img, tensor_img

# ----- Predict Mask with Adaptive Thresholding and Enhancement -----
def predict_mask(image_tensor):
    """
    Predict tumor mask with adaptive threshold and morphological enhancement.
    Returns mask and diagnostic information.
    """
    with torch.no_grad():
        output = model(image_tensor)
        pred_mask = output[0, 0].cpu().numpy().astype(np.float32)

        # Smooth the probability map so isolated speckles do not trigger
        # a tumor prediction.
        pred_mask = cv2.GaussianBlur(pred_mask, (5, 5), 0)
        
        # Debug: Print prediction statistics
        max_pred = np.max(pred_mask)
        mean_pred = np.mean(pred_mask)
        peak_pred = np.percentile(pred_mask, 99)
        
        print(f"Max prediction value: {max_pred:.6f}")
        print(f"Mean prediction value: {mean_pred:.6f}")
        
        # Use Otsu thresholding on the probability map with a reasonable
        # lower bound. This works better than a fixed 0.05 floor for both
        # bright tumors and clean normal scans.
        pred_mask_uint8 = np.clip(pred_mask * 255.0, 0, 255).astype(np.uint8)
        otsu_threshold, _ = cv2.threshold(
            pred_mask_uint8, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU
        )
        threshold = max(0.20, float(otsu_threshold) / 255.0)
        print(f"Applied threshold: {threshold:.6f}")
        
        binary_mask = (pred_mask > threshold).astype(np.uint8)
        
        # Morphological enhancement to connect fragmented tumor regions
        kernel = np.ones((3, 3), np.uint8)
        binary_mask = cv2.morphologyEx(binary_mask, cv2.MORPH_OPEN, kernel)
        binary_mask = cv2.morphologyEx(binary_mask, cv2.MORPH_CLOSE, kernel)
        binary_mask, largest_component_area = keep_largest_component(binary_mask)
        
        # Count tumor pixels for debug
        tumor_pixels = np.sum(binary_mask)
        component_confidence = float(np.mean(pred_mask[binary_mask == 1])) if tumor_pixels > 0 else 0.0
        print(f"Tumor pixel count: {tumor_pixels}")
        
        return binary_mask, {
            "max_pred": float(max_pred),
            "mean_pred": float(mean_pred),
            "peak_pred": float(peak_pred),
            "threshold": threshold,
            "tumor_pixels": int(tumor_pixels),
            "largest_component_area": int(largest_component_area),
            "component_confidence": round(component_confidence, 6)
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

    # Confidence is more meaningful when it reflects the detected region
    # instead of a single hot pixel somewhere in the image.
    confidence = float(pred_diagnostics["component_confidence"] * 100)

    color_img = original_img_rgb.copy()

    # Gate the final decision using both component size and confidence.
    tumor_detected = bool(
        (pred_diagnostics["largest_component_area"] >= 120 and pred_diagnostics["component_confidence"] >= 0.35)
        or
        (pred_diagnostics["largest_component_area"] >= 60 and pred_diagnostics["max_pred"] >= 0.85)
    )

    if not tumor_detected:
        mask_resized = np.zeros_like(mask_resized)

    # Perform analysis only after the final detection decision.
    area_percent = calculate_tumor_area(mask_resized)
    severity = calculate_severity(area_percent) if tumor_detected else "None"
    location = detect_hemisphere(mask_resized)
    bbox_info = get_tumor_bbox(mask_resized)
    
    if tumor_detected:
        contours, _ = cv2.findContours(mask_resized, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for cnt in contours:
            if cv2.contourArea(cnt) > 20:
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
        "peak_prediction": round(pred_diagnostics["peak_pred"], 6),
        "component_confidence": round(pred_diagnostics["component_confidence"], 6),
        "threshold_applied": round(pred_diagnostics["threshold"], 6)
    }
    
    return color_img, analysis_results

# ----- FastAPI Application -----
app = FastAPI(title="Brain Tumor Detection API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Serve the static compiled React frontend if running in Desktop mode
if os.environ.get("DESKTOP_ENV") == "1":
    from fastapi.responses import HTMLResponse
    import sys
    
    possible_paths = [
        os.path.join(BASE_DIR, "Front end", "dist"),
        os.path.join(getattr(sys, '_MEIPASS', ''), "Front end", "dist"),
        os.path.join(os.path.dirname(sys.executable), "_internal", "Front end", "dist"),
        os.path.join(os.path.dirname(os.path.abspath(__file__)), "Front end", "dist")
    ]
    
    found_dist = None
    for p in possible_paths:
        if p and os.path.exists(p) and os.path.isdir(p):
            found_dist = p
            break
            
    if found_dist:
        assets_path = os.path.join(found_dist, "assets")
        if os.path.exists(assets_path):
            app.mount("/assets", StaticFiles(directory=assets_path), name="assets")
            
        @app.get("/")
        def serve_index():
            index_path = os.path.join(found_dist, "index.html")
            if os.path.exists(index_path):
                with open(index_path, "r", encoding="utf-8") as f:
                    return HTMLResponse(content=f.read())
            return HTMLResponse(f"<h1>Error: index.html not found in {found_dist}</h1>")
    else:
        @app.get("/")
        def serve_error():
            debug_info = "<h1>Failed to find React App 'dist' folder</h1><ul>"
            for p in possible_paths:
                debug_info += f"<li>Checked: {p}</li>"
            return HTMLResponse(content=debug_info)

@app.post("/predict")
async def predict_endpoint(file: UploadFile = File(...)):
    global last_result_img, last_analysis_results
    
    # Read the image
    contents = await file.read()
    nparr = np.frombuffer(contents, np.uint8)
    img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
    
    if img is None:
        raise HTTPException(status_code=400, detail="Invalid image file")
        
    temp_path = "temp_upload.jpg"
    cv2.imwrite(temp_path, img)
    
    try:
        original_img, tensor_img = preprocess_image(temp_path)
        mask, pred_diagnostics = predict_mask(tensor_img)
        result_img_np, analysis_results = visualize_result(original_img, mask, pred_diagnostics)

        last_result_img = Image.fromarray(result_img_np)
        last_analysis_results = analysis_results
        
        # Convert result_img_np to base64
        _, buffer = cv2.imencode('.jpg', result_img_np)
        img_base64 = base64.b64encode(buffer).decode('utf-8')
        
        return JSONResponse({
            "analysis": analysis_results,
            "image_base64": img_base64
        })
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
    finally:
        if os.path.exists(temp_path):
            os.remove(temp_path)

@app.post("/report")
async def report_endpoint(
    name: str = Form(...),
    age: str = Form(...),
    gender: str = Form(...),
    doctor: str = Form(...),
    save_path_override: str = Form(None)
):
    global last_result_img, last_analysis_results
    
    if last_result_img is None or last_analysis_results is None:
        raise HTTPException(status_code=400, detail="No detection result to save. Run detection first.")
        
    is_desktop_save = bool(save_path_override)
    save_path = save_path_override if is_desktop_save else f"report_{datetime.now().strftime('%Y%m%d_%H%M%S')}.pdf"
    
    try:
        temp_img_path = "temp_result.png"
        last_result_img.save(temp_img_path)

        doc = SimpleDocTemplate(save_path, pagesize=A4, topMargin=36, bottomMargin=36)
        styles = getSampleStyleSheet()
        elements = []

        # Title
        elements.append(Paragraph("Brain Tumor Detection Report", styles['Title']))
        elements.append(Spacer(1, 8))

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
        elements.append(Spacer(1, 8))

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
        elements.append(Spacer(1, 8))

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
        elements.append(Spacer(1, 8))

        # MRI Image with Segmentation
        with Image.open(temp_img_path) as preview_image:
            img_width, img_height = preview_image.size

        max_width = 280
        max_height = 280
        scale = min(max_width / img_width, max_height / img_height)
        pdf_image = RLImage(
            temp_img_path,
            width=img_width * scale,
            height=img_height * scale
        )
        pdf_image.hAlign = "CENTER"

        elements.append(KeepTogether([
            Paragraph("MRI Image with Tumor Segmentation", styles['Heading2']),
            Spacer(1, 6),
            pdf_image
        ]))

        doc.build(elements)
        os.remove(temp_img_path)

        if is_desktop_save:
            return JSONResponse({"message": "Report saved successfully", "path": save_path})
        return FileResponse(save_path, media_type="application/pdf", filename=save_path)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
