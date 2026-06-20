import React from 'react';
import { ActivityIcon } from 'lucide-react';

export function AnalysisResults({ results }: any) {
  const displayResults = results ? [
    { label: 'Diagnosis', value: results.diagnosis, isPlaceholder: false, isAlert: results.detected },
    { label: 'Tumor Area', value: `${results.area_percent}%`, isPlaceholder: false },
    { label: 'Severity', value: results.severity, isPlaceholder: false },
    { label: 'Location', value: results.location, isPlaceholder: false },
    { label: 'Confidence', value: `${results.confidence}%`, isPlaceholder: false },
    { label: 'Tumor Size', value: results.bbox_size, isPlaceholder: false }
  ] : [
    { label: 'Diagnosis', value: 'Waiting for MRI image', isPlaceholder: true },
    { label: 'Tumor Area', value: 'N/A', isPlaceholder: true },
    { label: 'Severity', value: 'N/A', isPlaceholder: true },
    { label: 'Location', value: 'N/A', isPlaceholder: true },
    { label: 'Confidence', value: 'N/A', isPlaceholder: true },
    { label: 'Tumor Size', value: 'N/A', isPlaceholder: true }
  ];

  return (
    <div className="bg-white rounded-2xl shadow-sm border border-[#e8eaed] overflow-hidden relative">
      <div className="absolute left-0 top-0 bottom-0 w-1 bg-[#0891b2]"></div>

      <div className="p-6 pl-8">
        <div className="flex items-center gap-2.5 mb-6">
          <ActivityIcon className="w-[18px] h-[18px] text-[#0891b2]" />
          <h2 className="text-lg font-semibold text-[#202124]">
            Analysis Results
          </h2>
        </div>

        <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-3 gap-y-5 gap-x-10">
          {displayResults.map((item, index) => (
            <div key={index} className="flex flex-col gap-1">
              <span className="text-xs font-semibold text-[#0891b2] uppercase tracking-wider">
                {item.label}
              </span>
              <span
                className={`text-[15px] ${item.isPlaceholder ? 'text-[#9aa0a6]' : item.isAlert ? 'text-[#d32f2f] font-bold' : 'text-[#202124] font-medium'}`}>
                {item.value}
              </span>
            </div>
          ))}
        </div>
      </div>
    </div>
  );
}