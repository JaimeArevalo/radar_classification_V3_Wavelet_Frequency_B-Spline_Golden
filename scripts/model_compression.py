#!/usr/bin/env python3
"""
Model Compression Script for Optimized Radar Signal Classifier
Applies additional compression techniques to further reduce model size
"""

import os
import sys
import numpy as np
import tensorflow as tf
import logging
from pathlib import Path

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

def quantize_model(model_path, output_path):
    """
    Quantize model to float16 for size reduction
    
    Args:
        model_path (str): Path to original model
        output_path (str): Path to save quantized model
    """
    logger.info("Applying model quantization...")
    
    try:
        # Load model
        model = tf.keras.models.load_model(model_path)
        
        # Convert to TFLite with quantization
        converter = tf.lite.TFLiteConverter.from_keras_model(model)
        converter.optimizations = [tf.lite.Optimize.DEFAULT]
        converter.target_spec.supported_types = [tf.float16]
        
        # Convert model
        tflite_model = converter.convert()
        
        # Save quantized model
        with open(output_path, 'wb') as f:
            f.write(tflite_model)
        
        # Calculate size reduction
        original_size = os.path.getsize(model_path) / (1024 * 1024)  # MB
        quantized_size = os.path.getsize(output_path) / (1024 * 1024)  # MB
        
        logger.info(f"Quantization completed:")
        logger.info(f"  Original size: {original_size:.2f} MB")
        logger.info(f"  Quantized size: {quantized_size:.2f} MB")
        logger.info(f"  Size reduction: {((original_size - quantized_size) / original_size) * 100:.1f}%")
        
        return True
        
    except Exception as e:
        logger.error(f"Quantization failed: {e}")
        return False

def apply_pruning(model_path, output_path, sparsity=0.5):
    """
    Apply pruning to remove less important connections
    
    Args:
        model_path (str): Path to original model
        output_path (str): Path to save pruned model
        sparsity (float): Target sparsity (0.0 to 1.0)
    """
    logger.info(f"Applying model pruning with {sparsity*100:.0f}% sparsity...")
    
    try:
        # Load model
        model = tf.keras.models.load_model(model_path)
        
        # Apply pruning
        pruning_schedule = tfmot.sparsity.keras.PolynomialDecay(
            initial_sparsity=0.0,
            final_sparsity=sparsity,
            begin_step=0,
            end_step=1000
        )
        
        # Prune the model
        model_for_pruning = tfmot.sparsity.keras.prune_low_magnitude(
            model, pruning_schedule=pruning_schedule
        )
        
        # Compile the pruned model
        model_for_pruning.compile(
            optimizer='adam',
            loss='sparse_categorical_crossentropy',
            metrics=['accuracy']
        )
        
        # Strip pruning wrapper
        model_pruned = tfmot.sparsity.keras.strip_pruning(model_for_pruning)
        
        # Save pruned model
        model_pruned.save(output_path)
        
        # Calculate parameter reduction
        original_params = model.count_params()
        pruned_params = model_pruned.count_params()
        
        logger.info(f"Pruning completed:")
        logger.info(f"  Original parameters: {original_params:,}")
        logger.info(f"  Pruned parameters: {pruned_params:,}")
        logger.info(f"  Parameter reduction: {((original_params - pruned_params) / original_params) * 100:.1f}%")
        
        return True
        
    except Exception as e:
        logger.error(f"Pruning failed: {e}")
        return False

def create_model_summary(model_path):
    """
    Create detailed model summary
    
    Args:
        model_path (str): Path to model
    """
    logger.info("Creating model summary...")
    
    try:
        # Load model
        model = tf.keras.models.load_model(model_path)
        
        # Get model info
        param_count = model.count_params()
        model_size_mb = (param_count * 4) / (1024 * 1024)  # Assuming float32
        
        # Print summary
        print("\n" + "="*50)
        print("📊 MODEL SUMMARY")
        print("="*50)
        print(f"🏗️  Architecture: {type(model).__name__}")
        print(f"📊 Parameters: {param_count:,}")
        print(f"💾 Size: {model_size_mb:.2f} MB")
        print(f"🔧 Input shape: {model.input_shape}")
        print(f"🎯 Output shape: {model.output_shape}")
        print("="*50)
        
        # Model summary
        model.summary()
        
        return True
        
    except Exception as e:
        logger.error(f"Model summary failed: {e}")
        return False

def main():
    """Main compression pipeline"""
    logger.info("🚀 Starting Model Compression Pipeline")
    
    # Check if model exists
    model_path = "results/models/final_model.h5"
    if not os.path.exists(model_path):
        logger.error(f"Model not found at {model_path}")
        logger.error("Please train the model first using main.py")
        return False
    
    # Create compression directory
    compression_dir = "results/models/compressed"
    os.makedirs(compression_dir, exist_ok=True)
    
    # 1. Create model summary
    logger.info("STEP 1: Creating model summary")
    create_model_summary(model_path)
    
    # 2. Apply quantization
    logger.info("STEP 2: Applying quantization")
    quantized_path = os.path.join(compression_dir, "model_quantized.tflite")
    quantize_success = quantize_model(model_path, quantized_path)
    
    # 3. Apply pruning (if TensorFlow Model Optimization Toolkit is available)
    logger.info("STEP 3: Applying pruning")
    pruned_path = os.path.join(compression_dir, "model_pruned.h5")
    
    try:
        import tensorflow_model_optimization as tfmot
        prune_success = apply_pruning(model_path, pruned_path, sparsity=0.3)
    except ImportError:
        logger.warning("TensorFlow Model Optimization Toolkit not available. Skipping pruning.")
        prune_success = False
    
    # Print final summary
    print("\n" + "="*60)
    print("🎯 COMPRESSION SUMMARY")
    print("="*60)
    
    if quantize_success:
        original_size = os.path.getsize(model_path) / (1024 * 1024)
        quantized_size = os.path.getsize(quantized_path) / (1024 * 1024)
        print(f"✅ Quantization: {original_size:.2f} MB → {quantized_size:.2f} MB")
    
    if prune_success:
        print(f"✅ Pruning: Applied 30% sparsity")
    
    print(f"📁 Compressed models saved in: {compression_dir}")
    print("="*60)
    
    return quantize_success or prune_success

if __name__ == "__main__":
    try:
        success = main()
        if success:
            print("\n✅ Model compression completed successfully!")
            sys.exit(0)
        else:
            print("\n❌ Model compression failed!")
            sys.exit(1)
    except Exception as e:
        logger.error(f"Compression failed with exception: {e}")
        print(f"\n💥 Compression failed with exception: {e}")
        sys.exit(1) 