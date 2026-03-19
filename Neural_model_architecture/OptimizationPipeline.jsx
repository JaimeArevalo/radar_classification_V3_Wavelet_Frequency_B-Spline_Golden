import React from 'react';

const OptimizationPipeline = () => {
  const stages = [
    {
      number: 1,
      title: "Wavelet Scale Optimization",
      description: "Reduce F-B-Spline decomposition",
      detail: "7 → 4 scales",
      icon: "📊",
      color: "#2563eb"
    },
    {
      number: 2,
      title: "Statistical Feature Selection",
      description: "SelectKBest with f_classif",
      detail: "Top 120 coefficients",
      icon: "🎯",
      color: "#7c3aed"
    },
    {
      number: 3,
      title: "Architecture Redesign",
      description: "Streamlined neural network",
      detail: "120→64→32→7",
      icon: "🧠",
      color: "#db2777"
    },
    {
      number: 4,
      title: "Model Compression",
      description: "Precision & regularization",
      detail: "float16 + dropout",
      icon: "📦",
      color: "#ea580c"
    },
    {
      number: 5,
      title: "Training Optimization",
      description: "Hyperparameter tuning",
      detail: "LR & regularization",
      icon: "⚡",
      color: "#16a34a"
    }
  ];

  const metrics = [
    { label: "Parameters", before: "238,983", after: "10,439", reduction: "95.6%" },
    { label: "Model Size", before: "0.93 MB", after: "0.04 MB", reduction: "96.7%" },
    { label: "Accuracy", before: "99.43%", after: "97.93%", reduction: "1.5% trade-off" }
  ];

  return (
    <div className="font-sans max-w-5xl mx-auto p-6 bg-gradient-to-br from-slate-50 to-gray-100 rounded-xl">
      {/* Title */}
      <div className="text-center mb-8">
        <h1 className="text-2xl font-bold text-slate-800 mb-2">
          Model Optimization Framework
        </h1>
        <p className="text-sm text-slate-500">
          Five-Stage Pipeline for Radar Signal Classification
        </p>
      </div>

      {/* Pipeline Stages */}
      <div className="relative mb-10">
        {/* Connecting Line */}
        <div 
          className="absolute top-10 left-16 right-16 h-1 rounded-full z-0"
          style={{
            background: 'linear-gradient(90deg, #2563eb, #7c3aed, #db2777, #ea580c, #16a34a)'
          }}
        />

        <div className="flex items-start justify-between relative z-10">
          {stages.map((stage, index) => (
            <div key={index} className="flex flex-col items-center w-40">
              {/* Circle with number */}
              <div 
                className="w-20 h-20 rounded-full flex flex-col items-center justify-center shadow-lg mb-3"
                style={{ backgroundColor: stage.color }}
              >
                <span className="text-2xl">{stage.icon}</span>
                <span className="text-white text-xs font-semibold">
                  Stage {stage.number}
                </span>
              </div>

              {/* Stage Card */}
              <div 
                className="bg-white rounded-lg p-3 w-full shadow-md"
                style={{ borderTop: `3px solid ${stage.color}` }}
              >
                <h3 className="text-xs font-bold text-slate-800 mb-1.5 text-center">
                  {stage.title}
                </h3>
                <p className="text-xs text-slate-500 mb-1.5 text-center">
                  {stage.description}
                </p>
                <div className="bg-slate-100 rounded px-2 py-1 text-center">
                  <code 
                    className="text-xs font-semibold"
                    style={{ color: stage.color }}
                  >
                    {stage.detail}
                  </code>
                </div>
              </div>
            </div>
          ))}
        </div>
      </div>

      {/* Results Section */}
      <div className="bg-white rounded-xl p-6 shadow-md">
        <h2 className="text-lg font-bold text-slate-800 mb-5 text-center">
          Optimization Results
        </h2>

        <div className="flex justify-around gap-4 mb-6">
          {metrics.map((metric, index) => (
            <div 
              key={index} 
              className="flex-1 text-center p-4 bg-slate-50 rounded-lg"
            >
              <div className="text-xs font-semibold text-slate-500 mb-3 uppercase tracking-wide">
                {metric.label}
              </div>
              
              <div className="flex items-center justify-center gap-2 mb-2">
                <span className="text-sm text-slate-400 line-through">
                  {metric.before}
                </span>
                <span className="text-green-600 text-base">→</span>
                <span className="text-lg font-bold text-green-600">
                  {metric.after}
                </span>
              </div>
              
              <div 
                className={`inline-block text-xs font-semibold px-3 py-1 rounded-full ${
                  index === 2 
                    ? 'bg-yellow-100 text-yellow-800' 
                    : 'bg-green-100 text-green-800'
                }`}
              >
                {metric.reduction}
              </div>
            </div>
          ))}
        </div>

        {/* Arrow showing flow */}
        <div className="mt-6 p-4 rounded-lg flex items-center justify-center gap-4"
          style={{
            background: 'linear-gradient(90deg, rgba(37, 99, 235, 0.1), rgba(22, 163, 74, 0.1))'
          }}
        >
          <div className="bg-blue-600 text-white px-4 py-2 rounded-md text-xs font-semibold">
            Original Model
          </div>
          <div className="flex items-center text-slate-500 text-xl">
            ━━━▶
          </div>
          <div className="bg-green-600 text-white px-4 py-2 rounded-md text-xs font-semibold">
            Optimized Model
          </div>
          <span className="text-xs text-slate-500 ml-2">
            Enables deployment on resource-constrained embedded systems
          </span>
        </div>
      </div>

      {/* Caption */}
      <p className="text-center text-xs text-slate-500 mt-4 italic">
        Fig. X. Five-stage optimization pipeline achieving 95.6% parameter reduction 
        while maintaining 97.93% classification accuracy for radar signal classification.
      </p>
    </div>
  );
};

export default OptimizationPipeline;

