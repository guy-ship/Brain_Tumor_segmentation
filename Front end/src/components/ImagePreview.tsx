import React, { useRef } from 'react';
import { UploadCloudIcon } from 'lucide-react';

export function ImagePreview({ previewUrl, onImageSelect }: any) {
  const fileInputRef = useRef<HTMLInputElement>(null);

  const handleFileChange = (e: React.ChangeEvent<HTMLInputElement>) => {
    if (e.target.files && e.target.files[0]) {
      onImageSelect(e.target.files[0]);
    }
  };

  const handleDrop = (e: React.DragEvent<HTMLDivElement>) => {
    e.preventDefault();
    if (e.dataTransfer.files && e.dataTransfer.files[0]) {
      onImageSelect(e.dataTransfer.files[0]);
    }
  };

  return (
    <div className="bg-white rounded-2xl shadow-sm border border-[#e8eaed] p-6 h-full flex flex-col">
      <h2 className="text-lg font-semibold text-[#202124] mb-6">
        MRI Image Preview
      </h2>

      <input 
        type="file" 
        ref={fileInputRef} 
        onChange={handleFileChange} 
        accept="image/*" 
        className="hidden" 
      />

      <div 
        className={`flex-1 min-h-[320px] rounded-xl flex flex-col items-center justify-center cursor-pointer transition-all ${
          previewUrl ? 'bg-black' : 'border-2 border-dashed border-[#0891b2]/30 bg-[#f0fdfa] group'
        }`}
        onClick={() => !previewUrl && fileInputRef.current?.click()}
        onDragOver={(e) => e.preventDefault()}
        onDrop={handleDrop}
      >
        {previewUrl ? (
          <img 
            src={previewUrl} 
            alt="MRI Preview" 
            className="max-h-[400px] w-auto h-auto object-contain rounded-xl shadow-md"
          />
        ) : (
          <>
            <div className="bg-[#0891b2] p-4 rounded-full mb-4 group-hover:scale-105 transition-transform">
              <UploadCloudIcon className="w-8 h-8 text-white" />
            </div>
            <p className="text-[#202124] font-medium mb-1">
              Drag and drop MRI image here
            </p>
            <p className="text-[#5f6368] text-sm">
              or{' '}
              <span className="text-[#1a73e8] font-medium group-hover:underline">
                Browse files
              </span>
            </p>
            <p className="text-[#9aa0a6] text-xs mt-4">
              Supports DICOM, PNG, JPG (Max 50MB)
            </p>
          </>
        )}
      </div>
    </div>
  );
}