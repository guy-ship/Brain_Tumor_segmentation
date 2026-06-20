import React, { useState } from 'react';
import { motion } from 'framer-motion';
import { Header } from './components/Header';
import { AnalysisResults } from './components/AnalysisResults';
import { PatientForm } from './components/PatientForm';
import { ImagePreview } from './components/ImagePreview';
import { ActionBar } from './components/ActionBar';

const containerVariants = {
  hidden: { opacity: 0 },
  show: { opacity: 1, transition: { staggerChildren: 0.1 } }
};
const itemVariants = {
  hidden: { opacity: 0, y: 16 },
  show: { opacity: 1, y: 0, transition: { duration: 0.35, ease: 'easeOut' } }
};

export function App() {
  const [selectedFile, setSelectedFile] = useState<File | null>(null);
  const [previewUrl, setPreviewUrl] = useState<string | null>(null);
  const [resultImageBase64, setResultImageBase64] = useState<string | null>(null);
  const [analysisResults, setAnalysisResults] = useState<any>(null);
  const [isDetecting, setIsDetecting] = useState(false);
  const [isDownloading, setIsDownloading] = useState(false);

  const [patientDetails, setPatientDetails] = useState({
    name: '',
    age: '',
    gender: 'Male',
    doctor: ''
  });

  const handleImageSelect = (file: File) => {
    setSelectedFile(file);
    setPreviewUrl(URL.createObjectURL(file));
    setResultImageBase64(null);
    setAnalysisResults(null);
  };

  const handleRunDetection = async () => {
    if (!selectedFile) return alert('Please load an image first.');
    setIsDetecting(true);
    
    const formData = new FormData();
    formData.append('file', selectedFile);

    try {
      const resp = await fetch('http://localhost:8000/predict', {
        method: 'POST',
        body: formData,
      });
      const data = await resp.json();
      if (resp.ok) {
        setAnalysisResults(data.analysis);
        setResultImageBase64(`data:image/jpeg;base64,${data.image_base64}`);
      } else {
        alert('Prediction failed: ' + data.detail);
      }
    } catch (err) {
      console.error(err);
      alert('Error connecting to backend.');
    } finally {
      setIsDetecting(false);
    }
  };

  const handleSaveReport = async () => {
    if (!analysisResults) return alert('Please run detection first.');
    if (!patientDetails.name || !patientDetails.age || !patientDetails.doctor) {
      return alert('Please fill in patient details (Name, Age, Doctor).');
    }
    
    setIsDownloading(true);
    let savePath = null;
    try {
      if ((window as any).pywebview && (window as any).pywebview.api) {
        savePath = await (window as any).pywebview.api.trigger_save_dialog('Brain_Tumor_Report.pdf');
        if (!savePath) {
          setIsDownloading(false);
          return; // user cancelled native dialog
        }
      }

      const formData = new FormData();
      formData.append('name', patientDetails.name);
      formData.append('age', patientDetails.age);
      formData.append('gender', patientDetails.gender);
      formData.append('doctor', patientDetails.doctor);
      if (savePath) {
        formData.append('save_path_override', savePath);
      }

      const resp = await fetch('http://localhost:8000/report', {
        method: 'POST',
        body: formData
      });
      
      if (resp.ok) {
        if (savePath) {
          const data = await resp.json();
          alert('Report saved to: ' + data.path);
        } else {
          const blob = await resp.blob();
          const url = window.URL.createObjectURL(blob);
          const a = document.createElement('a');
          a.href = url;
          a.download = 'Brain_Tumor_Report.pdf';
          document.body.appendChild(a);
          a.click();
          window.URL.revokeObjectURL(url);
        }
      } else {
        const data = await resp.json();
        alert('Report generation failed: ' + data.detail);
      }
    } catch (err) {
      console.error(err);
      alert('Error connecting to backend.');
    } finally {
      setIsDownloading(false);
    }
  };

  return (
    <div className="min-h-screen bg-[#f8f9fa] font-sans selection:bg-[#d2e3fc] selection:text-[#1a73e8]">
      <Header />

      <main className="max-w-7xl mx-auto px-4 sm:px-6 py-8">
        <motion.div
          variants={containerVariants}
          initial="hidden"
          animate="show"
          className="flex flex-col gap-6">
          
          <motion.div variants={itemVariants}>
            <AnalysisResults results={analysisResults} />
          </motion.div>

          <div className="grid grid-cols-1 lg:grid-cols-12 gap-6 items-stretch">
            <motion.div variants={itemVariants} className="lg:col-span-5">
              <PatientForm details={patientDetails} onChange={setPatientDetails} />
            </motion.div>
            <motion.div variants={itemVariants} className="lg:col-span-7">
              <ImagePreview previewUrl={resultImageBase64 || previewUrl} onImageSelect={handleImageSelect} />
            </motion.div>
          </div>

          <motion.div variants={itemVariants} className="pt-2">
            <ActionBar 
              onImageSelect={handleImageSelect}
              onRunDetection={handleRunDetection}
              onSaveReport={handleSaveReport}
              isDetecting={isDetecting}
              isDownloading={isDownloading}
              hasResults={!!analysisResults}
            />
          </motion.div>
        </motion.div>
      </main>
    </div>
  );
}