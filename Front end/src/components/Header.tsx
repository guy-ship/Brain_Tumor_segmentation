import React from 'react';
import { BrainIcon } from 'lucide-react';
export function Header() {
  return (
    <header className="h-16 bg-white border-b border-[#e8eaed] px-6 flex items-center justify-between sticky top-0 z-20">
      <div className="flex items-center gap-3">
        <div className="bg-[#1a73e8] p-2 rounded-lg">
          <BrainIcon className="w-6 h-6 text-white" />
        </div>
        <div>
          <h1 className="text-xl font-semibold text-[#202124] tracking-tight">
            Brain Tumor Detection
          </h1>
        </div>
      </div>

      <div className="flex items-center gap-2 bg-[#e6f4ea] text-[#137333] px-3 py-1.5 rounded-full text-sm font-medium">
        <div className="w-2 h-2 rounded-full bg-[#0f9d58]"></div>
        Ready
      </div>
    </header>);

}