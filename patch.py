import codecs

with codecs.open('Brain tumor final - Copy.py', 'r', 'utf-8') as f:
    lines = f.readlines()

new_lines = []
for line in lines:
    if line.strip().startswith('from tkinter import'):
        new_lines.append('import base64\n')
        new_lines.append('import io\n')
        new_lines.append('from fastapi import FastAPI, UploadFile, File, Form, HTTPException\n')
        new_lines.append('from fastapi.middleware.cors import CORSMiddleware\n')
        new_lines.append('from fastapi.responses import FileResponse, JSONResponse\n')
    elif line.strip().startswith('# ----- GUI Functions -----'):
        break
    else:
        new_lines.append(line)

fastapi_code = """# ----- FastAPI Application -----
app = FastAPI(title="Brain Tumor Detection API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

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
    doctor: str = Form(...)
):
    global last_result_img, last_analysis_results
    
    if last_result_img is None or last_analysis_results is None:
        raise HTTPException(status_code=400, detail="No detection result to save. Run detection first.")
        
    save_path = f"report_{datetime.now().strftime('%Y%m%d_%H%M%S')}.pdf"
    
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

        return FileResponse(save_path, media_type="application/pdf", filename=save_path)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
"""

new_lines.append(fastapi_code)

with codecs.open('Brain tumor final - Copy.py', 'w', 'utf-8') as f:
    f.writelines(new_lines)
