import React from 'react';

export function PatientForm({ details, onChange }: any) {
  const handleChange = (e: React.ChangeEvent<HTMLInputElement>) => {
    onChange({ ...details, [e.target.id]: e.target.value });
  };

  const handleGenderChange = (gender: string) => {
    onChange({ ...details, gender });
  };

  return (
    <div className="bg-white rounded-2xl shadow-sm border border-[#e8eaed] p-6 h-full relative overflow-hidden">
      <div className="absolute top-0 left-0 right-0 h-[3px] bg-[#e8573a]"></div>

      <h2 className="text-lg font-semibold text-[#202124] mb-6 mt-1">
        Patient Information
      </h2>

      <form className="space-y-5" onSubmit={(e) => e.preventDefault()}>
        <div className="flex flex-col gap-1.5">
          <label htmlFor="name" className="text-sm font-medium text-[#5f6368]">
            Full Name
          </label>
          <input
            type="text"
            id="name"
            value={details.name}
            onChange={handleChange}
            className="w-full px-4 py-2.5 bg-white border border-[#dadce0] rounded-lg text-[#202124] placeholder-[#9aa0a6] focus:outline-none focus:border-[#1a73e8] focus:ring-1 focus:ring-[#1a73e8] transition-shadow"
            placeholder="Enter patient's full name"
          />
        </div>

        <div className="flex flex-col gap-1.5">
          <label htmlFor="age" className="text-sm font-medium text-[#5f6368]">
            Age
          </label>
          <input
            type="number"
            id="age"
            value={details.age}
            onChange={handleChange}
            className="w-full px-4 py-2.5 bg-white border border-[#dadce0] rounded-lg text-[#202124] placeholder-[#9aa0a6] focus:outline-none focus:border-[#1a73e8] focus:ring-1 focus:ring-[#1a73e8] transition-shadow"
            placeholder="e.g. 45"
          />
        </div>

        <div className="flex flex-col gap-1.5">
          <label className="text-sm font-medium text-[#5f6368]">Gender</label>
          <div className="flex bg-[#f1f3f4] p-1 rounded-lg">
            {['Male', 'Female'].map((g) => (
              <button
                key={g}
                type="button"
                onClick={() => handleGenderChange(g)}
                className={`flex-1 py-2 text-sm font-medium rounded-md transition-all ${details.gender === g ? 'bg-white text-[#1a73e8] shadow-sm' : 'text-[#5f6368] hover:text-[#202124]'}`}>
                {g}
              </button>
            ))}
          </div>
        </div>

        <div className="flex flex-col gap-1.5">
          <label htmlFor="doctor" className="text-sm font-medium text-[#5f6368]">
            Doctor Name
          </label>
          <input
            type="text"
            id="doctor"
            value={details.doctor}
            onChange={handleChange}
            className="w-full px-4 py-2.5 bg-white border border-[#dadce0] rounded-lg text-[#202124] placeholder-[#9aa0a6] focus:outline-none focus:border-[#1a73e8] focus:ring-1 focus:ring-[#1a73e8] transition-shadow"
            placeholder="Attending doctor"
          />
        </div>
      </form>
    </div>
  );
}