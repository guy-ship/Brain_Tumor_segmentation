import React, { useRef } from 'react';
import { UploadIcon, PlayIcon, DownloadIcon } from 'lucide-react';

export function ActionBar({ 
  onImageSelect, 
  onRunDetection, 
  onSaveReport, 
  isDetecting, 
  isDownloading, 
  hasResults 
}: any) {
  const fileInputRef = useRef<HTMLInputElement>(null);

  const handleFileChange = (e: React.ChangeEvent<HTMLInputElement>) => {
    if (e.target.files && e.target.files[0]) {
      onImageSelect(e.target.files[0]);
    }
  };

  return (
    <div className="flex flex-col sm:flex-row items-center justify-between gap-4">
      <input 
        type="file" 
        ref={fileInputRef} 
        onChange={handleFileChange} 
        accept="image/*" 
        className="hidden" 
      />
      
      <button 
        onClick={() => fileInputRef.current?.click()}
        disabled={isDetecting}
        className="w-full sm:w-auto flex items-center justify-center gap-2 px-6 py-2.5 rounded-full border border-[#0891b2] text-[#0891b2] hover:bg-[#f0fdfa] font-medium transition-colors focus:outline-none focus:ring-2 focus:ring-[#0891b2]/30 disabled:opacity-50">
        <UploadIcon className="w-4 h-4" />
        Load Image
      </button>

      <button 
        onClick={onRunDetection}
        disabled={isDetecting}
        className="w-full sm:w-auto flex items-center justify-center gap-2 px-8 py-2.5 rounded-full bg-[#1a73e8] text-white hover:bg-[#1557b0] font-medium transition-colors shadow-sm focus:outline-none focus:ring-2 focus:ring-offset-2 focus:ring-[#1a73e8] disabled:opacity-50 disabled:cursor-not-allowed">
        <PlayIcon className="w-4 h-4 fill-current" />
        {isDetecting ? 'Detecting...' : 'Run Detection'}
      </button>

      <button 
        onClick={onSaveReport}
        disabled={!hasResults || isDownloading}
        className="w-full sm:w-auto flex items-center justify-center gap-2 px-6 py-2.5 rounded-full border border-[#e8573a] text-[#e8573a] hover:bg-[#fef2f0] font-medium transition-colors focus:outline-none focus:ring-2 focus:ring-[#e8573a]/30 disabled:opacity-50 disabled:cursor-not-allowed">
        <DownloadIcon className="w-4 h-4" />
        {isDownloading ? 'Saving...' : 'Save PDF Report'}
      </button>
    </div>
  );
}