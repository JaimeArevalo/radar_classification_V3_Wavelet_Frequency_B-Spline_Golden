#!/usr/bin/env python3
"""
Convert Keras model to Core ML format for iOS deployment
Run this script from the radar_classification_V3_Wavelet_Frequency_B-Spline_Golden directory
Make sure TensorFlow and coremltools are installed: pip3 install tensorflow coremltools
"""

import os
import sys

# Try to import required libraries
try:
    import coremltools as ct
    import tensorflow as tf
    import numpy as np
    import logging
except ImportError as e:
    print(f"Error: Missing required library. Please install with: pip3 install tensorflow coremltools")
    print(f"Missing: {e}")
    sys.exit(1)

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

def convert_model_to_coreml():
    """Convert the trained Keras model to Core ML format"""
    
    # Get absolute paths
    script_dir = os.path.dirname(os.path.abspath(__file__))
    model_path = os.path.join(script_dir, "results/models/final_model.h5")
    
    # Output to iOS project
    # Use .mlpackage for ML Program format (newer format)
    output_dir = "/Users/jaime07ag/Library/Mobile Documents/com~apple~CloudDocs/Downloads/Elva/Ray_Serve/Frequency_B-Spline_Optimizado/Frequency_B-Spline_Optimizado"
    output_path = os.path.join(output_dir, "RadarSignalClassifier.mlpackage")
    
    if not os.path.exists(model_path):
        logger.error(f"Model not found at {model_path}")
        logger.error("Please train the model first using main.py")
        return False
    
    logger.info(f"Loading Keras model from {model_path}")
    
    try:
        # Load the Keras model
        keras_model = tf.keras.models.load_model(model_path)
        
        logger.info("Model loaded successfully")
        logger.info(f"Input shape: {keras_model.input_shape}")
        logger.info(f"Output shape: {keras_model.output_shape}")
        
        # Save as SavedModel first (workaround for compatibility)
        import tempfile
        import shutil
        temp_dir = tempfile.mkdtemp()
        saved_model_path = os.path.join(temp_dir, "saved_model")
        
        try:
            logger.info("Saving model as SavedModel format...")
            # Use tf.saved_model.save for Keras 3 compatibility
            tf.saved_model.save(keras_model, saved_model_path)
            
            # Convert to Core ML
            logger.info("Converting to Core ML format...")
            
            # Create Core ML model from SavedModel
            # The input name is "inputs" as shown in the error message
            coreml_model = ct.convert(
                saved_model_path,
                source="tensorflow",
                inputs=[ct.TensorType(name="inputs", shape=(1, 120))],
                compute_units=ct.ComputeUnit.ALL  # Use CPU, GPU, and Neural Engine
            )
        finally:
            # Clean up temp directory
            shutil.rmtree(temp_dir, ignore_errors=True)
        
        # Add metadata
        coreml_model.author = "Radar Signal Classification Team"
        coreml_model.short_description = "Optimized Radar Signal Classifier using F-B-Spline Wavelet Features"
        coreml_model.version = "1.0"
        
        # Add input/output descriptions
        # Get input and output names from the model spec
        spec = coreml_model.get_spec()
        input_name = spec.description.input[0].name if spec.description.input else "inputs"
        output_name = spec.description.output[0].name if spec.description.output else "output"
        
        coreml_model.input_description[input_name] = "120-dimensional feature vector from F-B-Spline wavelet transform"
        coreml_model.output_description[output_name] = "Probability distribution over 7 signal classes"
        
        # Save the model
        output_dir = os.path.dirname(output_path)
        os.makedirs(output_dir, exist_ok=True)
        
        coreml_model.save(output_path)
        
        logger.info(f"✅ Core ML model saved to {output_path}")
        
        # Print model info
        logger.info("\n" + "="*50)
        logger.info("CORE ML MODEL INFORMATION")
        logger.info("="*50)
        logger.info(f"Input: {coreml_model.input_description}")
        logger.info(f"Output: {coreml_model.output_description}")
        logger.info(f"Compute Units: ALL (CPU, GPU, Neural Engine)")
        logger.info("="*50)
        
        return True
        
    except Exception as e:
        logger.error(f"Error converting model: {e}")
        import traceback
        logger.error(traceback.format_exc())
        return False

if __name__ == "__main__":
    success = convert_model_to_coreml()
    sys.exit(0 if success else 1)

