# Brain Tumor Segmentation and Detection System: Project Documentation

## 1. Introduction
The Brain Tumor Segmentation and Detection System is an advanced, AI-driven application designed to assist medical professionals in identifying and analyzing brain tumors from Magnetic Resonance Imaging (MRI) scans. Historically, tracking the precise boundaries of a tumor in MRI scans requires meticulous, time-consuming manual effort by highly trained radiologists. This project aims to automate that process by leveraging deep learning, specifically a Convolutional Neural Network (CNN) architecture known as U-Net. By providing a highly intuitive desktop application interface, clinicians can effortlessly upload patient MRI scans, run deep learning inference, and generate comprehensive, downloadable PDF medical reports.

The project demonstrates a seamless integration between a state-of-the-art machine learning backend and a modern user interface, packaged entirely as a standalone desktop application.

## 2. Core Concept
The core concept of this system revolves around **semantic image segmentation**. In computer vision, image segmentation is the process of partitioning a digital image into multiple segments (sets of pixels) to simplify or change the representation of an image into something more meaningful and easier to analyze.

In the context of this project:
- **Input:** A high-resolution 2D brain MRI scan.
- **Processing:** A trained deep learning model interprets the image's features and identifies complex patterns indicative of pathological brain tissue (tumors).
- **Output:** A binary mask (or a color-coded overlay) where every single pixel is classified as either "healthy tissue" or "tumor".

Beyond generating a segmented mask, the system immediately calculates clinical metrics based on the predicted area:
- **Tumor Area in Pixels:** The exact area occupied by the positive pixels.
- **Percentage Area:** The ratio of the tumor compared to the whole brain scan.
- **Hemisphere Location:** Utilizing bilateral symmetry, computing whether the mass resides predominantly in the left or right hemisphere.
- **Severity Estimation:** Delineating whether the tumor's size constitutes a mild, moderate, or severe condition based on custom parameters. 

By automating these processes natively, this software dramatically cuts down diagnostic time and standardizes the reporting pipeline for radiology workflows.

## 3. Technology Stack & Tools Used
To achieve high performance, modern design, and system portability, the architecture was divided into multiple powerful frameworks:

### 3.1. Deep Learning Framework: PyTorch & U-Net
At the heart of the project is the ML model, authored using **PyTorch**, a highly flexible open-source machine learning library. 
- **Model Architecture (U-Net):** U-Net is a CNN architecture initially developed for biomedical image segmentation. Its "U" shape comes from its encoder-decoder structure. The encoder gradually reduces the spatial dimensions of the image to extract high-level feature representations, while the decoder symmetrically up-samples those features to pinpoint the exact location of the tumor at a pixel level. Skip connections between the encoder and decoder ensure that fine, spatial details are preserved when reconstructing the final output mask.
- **Computer Vision (OpenCV):** The `cv2` (OpenCV) library is utilized for all raw image manipulations, contour finding (to draw bounding boxes around the tumor), resizing, bounding calculations, and normalization.

### 3.2. Backend Framework: FastAPI
The inference engine and the core logic are wrapped in an asynchronous web backend built using **FastAPI** (Python). 
- **High Performance:** FastAPI is built on Starlette and Pydantic, making it one of the fastest Python frameworks available.
- **API Endpoints:** The backend exposes robust API endpoints (`/predict` and `/report`). The `/predict` endpoint handles real-time multipart image uploads, executes the PyTorch inference, computes spatial diagnostics, and returns a Base64-encoded result image alongside JSON data.
- **PDF Generation:** Using the **ReportLab** library, the `/report` endpoint constructs a highly professional, formatted PDF document. This document weaves together the patient's information, the clinical metrics calculated during the prediction phase, and an embedded visual of the MRI overlay.

### 3.3. Frontend Framework: React + TypeScript + Tailwind CSS
To provide a smooth, reactive, and visually pleasing experience, the user interface was built with modern web technologies using Vite.
- **React.js:** A JavaScript library for building component-based user interfaces. It manages the state of the application—such as handling image selection, showing loading spinners while the heavy ML model runs, and storing clinical calculation results.
- **Tailwind CSS:** A utility-first CSS framework used to rapidly design the application interface. It provides modern layouts, clean typography, hovering animations, and a polished aesthetic without writing raw CSS from scratch.
- **Framer Motion:** Used to add subtle entrance animations, resulting in a premium, fluid user experience.

### 3.4. Desktop Application Packaging: PyWebView & PyInstaller
While the architecture relies on web-based technologies (FastAPI for the backend, React for the frontend), the system operates natively as an offline, standalone Desktop Software.
- **PyWebView:** This library launches a lightweight, native GUI window surrounding the local web server. It bridges the gap between Windows OS APIs and JavaScript. Specifically, it allows the React frontend to trigger the native Windows File Explorer "Save As" dialogue when downloading the PDF report, ensuring the application feels like native Windows software rather than a browser page.
- **PyInstaller:** To eliminate the need for end-users to install Python, PyTorch, Node.js, and endless dependencies, the entire stack is bundled inside a single executable (`.exe`). PyInstaller compiles the Python runtime, the FastAPI server, the PyTorch model files (`unet.pt`), and the pre-compiled static React folder (`dist`) into one portable file. The application extracts itself into memory securely when clicked and cleans up upon exit.

## 4. Architectural Workflow
1. **Application Launch:** When the user double-clicks the generated executable, a hidden terminal starts the FastAPI server locally. Simultaneously, a PyWebView desktop window launches to display the bundled React frontend.
2. **Data Input:** The user fills out a patient's details (Name, Age, Doctor) and uploads a raw MRI image to the interface.
3. **Inference Loop:** Pushing the "Run Detection" button sends an asynchronous HTTP POST request to the backend. The backend uses PyTorch to pass the tensor image into the U-Net model. 
4. **Calculations:** The model returns a binary probability mask. The backend uses OpenCV to calculate contours, bounding box width/height, area percentages, and spatial location metrics.
5. **UI Rendering:** The image and data are sent back to the frontend. The React application populates a clean table summarizing the clinical results alongside an overlaid visual showing the tumor in bright green boundaries.
6. **Report Generation:** Clicking "Save PDF Report" opens an OS-level file explorer. The UI passes the chosen file path and patient details to the `/report` backend endpoint, which leverages ReportLab to write a professional PDF directly to the user's hard drive.

## 5. Conclusion
This project successfully marries complex biomedical image analysis with modern software engineering practices. By building a neural network in PyTorch, wrapping it dynamically with FastAPI, creating an interactive React frontend, and fusing them into a standalone Windows executable, it provides a highly scalable and easily distributable diagnostic tool. Not only does it demonstrate deep learning capability, but it showcases how such models can genuinely be deployed into professional tools suitable for the medical industry.
