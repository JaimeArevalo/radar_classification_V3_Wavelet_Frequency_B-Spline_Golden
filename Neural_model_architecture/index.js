import React, { useState } from 'react';
import { createRoot } from 'react-dom/client';
import ModelArchitecture from './model_visualization.jsx';
import OptimizationPipeline from './OptimizationPipeline.jsx';
import { Cpu, TrendingUp } from 'lucide-react';

const App = () => {
  const [activeView, setActiveView] = useState('architecture');

  return (
    <div className="min-h-screen bg-gradient-to-br from-slate-50 to-gray-100">
      {/* Navigation Bar */}
      <div className="bg-white shadow-lg border-b border-gray-200 sticky top-0 z-50">
        <div className="max-w-7xl mx-auto px-6 py-4">
          <div className="flex items-center justify-between">
            <div className="flex items-center gap-3">
              <div className="p-2 bg-gradient-to-br from-blue-500 to-indigo-600 rounded-lg">
                <Cpu className="w-6 h-6 text-white" />
              </div>
              <h1 className="text-xl font-bold bg-gradient-to-r from-blue-600 to-indigo-600 bg-clip-text text-transparent">
                Neural Model Architecture
              </h1>
            </div>
            
            {/* Navigation Buttons */}
            <div className="flex gap-2">
              <button
                onClick={() => setActiveView('architecture')}
                className={`flex items-center gap-2 px-4 py-2 rounded-lg font-semibold text-sm transition-all duration-200 ${
                  activeView === 'architecture'
                    ? 'bg-blue-600 text-white shadow-md'
                    : 'bg-gray-100 text-gray-700 hover:bg-gray-200'
                }`}
              >
                <Cpu className="w-4 h-4" />
                Arquitectura
              </button>
              <button
                onClick={() => setActiveView('optimization')}
                className={`flex items-center gap-2 px-4 py-2 rounded-lg font-semibold text-sm transition-all duration-200 ${
                  activeView === 'optimization'
                    ? 'bg-green-600 text-white shadow-md'
                    : 'bg-gray-100 text-gray-700 hover:bg-gray-200'
                }`}
              >
                <TrendingUp className="w-4 h-4" />
                Optimización
              </button>
            </div>
          </div>
        </div>
      </div>

      {/* Content Area */}
      <div className="py-4">
        {activeView === 'architecture' ? (
          <ModelArchitecture />
        ) : (
          <OptimizationPipeline />
        )}
      </div>
    </div>
  );
};

const container = document.getElementById('app');
const root = createRoot(container);
root.render(<App />);