#!/usr/bin/env python3
"""
SNR Structure Analysis for Radar Classification Dataset
Analyzes the SNR structure in HDF5 dataset keys without loading full signals
"""

import h5py
import numpy as np
import ast
import logging
import os
from collections import defaultdict
import json

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

def analyze_snr_structure(dataset_path):
    """
    Analyze SNR structure in HDF5 dataset keys
    
    Args:
        dataset_path (str): Path to HDF5 dataset
        
    Returns:
        dict: Analysis results
    """
    logger.info(f"Analyzing SNR structure in {dataset_path}")
    
    if not os.path.exists(dataset_path):
        raise FileNotFoundError(f"Dataset not found: {dataset_path}")
    
    # Initialize analysis containers
    snr_mapping = {}
    snr_counts = defaultdict(int)
    modulation_snr_distribution = defaultdict(lambda: defaultdict(int))
    all_snr_indices = set()
    
    try:
        with h5py.File(dataset_path, 'r') as f:
            all_keys = list(f.keys())
            logger.info(f"Total keys in dataset: {len(all_keys)}")
            
            # Analyze each key
            for key in all_keys:
                try:
                    # Parse key as tuple
                    if isinstance(key, str):
                        key_tuple = ast.literal_eval(key)
                    else:
                        key_tuple = key
                    
                    # Extract components
                    modulation = key_tuple[0]
                    signal_type = key_tuple[1]
                    param1 = key_tuple[2]
                    snr_index = key_tuple[3]
                    
                    # Calculate SNR value using cyclic mapping
                    # Convert snr_index from string to int if necessary
                    if isinstance(snr_index, str):
                        snr_index = int(snr_index)
                    snr_dB = -20 + (snr_index % 20) * 2
                    
                    # Store mapping
                    snr_mapping[snr_index] = snr_dB
                    snr_counts[snr_dB] += 1
                    all_snr_indices.add(snr_index)
                    
                    # Track modulation-SNR distribution
                    modulation_key = f"{modulation}_{signal_type}"
                    modulation_snr_distribution[modulation_key][snr_dB] += 1
                    
                except Exception as e:
                    logger.warning(f"Could not parse key {key}: {e}")
                    continue
            
            # Generate analysis results
            analysis_results = {
                'total_keys': len(all_keys),
                'unique_snr_indices': len(all_snr_indices),
                'unique_snr_dB_values': len(snr_counts),
                'snr_mapping': dict(snr_mapping),
                'snr_distribution': dict(snr_counts),
                'modulation_snr_distribution': {
                    mod: dict(snr_dist) for mod, snr_dist in modulation_snr_distribution.items()
                },
                'available_snr_levels': sorted(snr_counts.keys()),
                'snr_range': {
                    'min': min(snr_counts.keys()) if snr_counts else None,
                    'max': max(snr_counts.keys()) if snr_counts else None
                }
            }
            
            logger.info(f"Analysis completed. Found {len(all_snr_indices)} unique SNR indices")
            logger.info(f"SNR range: {analysis_results['snr_range']['min']} to {analysis_results['snr_range']['max']} dB")
            
            return analysis_results
            
    except Exception as e:
        logger.error(f"Error analyzing dataset: {e}")
        raise

def save_analysis_results(results, output_dir):
    """
    Save analysis results to files
    
    Args:
        results (dict): Analysis results
        output_dir (str): Output directory
    """
    os.makedirs(output_dir, exist_ok=True)
    
    # Save JSON results
    json_path = os.path.join(output_dir, 'snr_analysis.json')
    with open(json_path, 'w') as f:
        json.dump(results, f, indent=2)
    
    # Save summary report
    summary_path = os.path.join(output_dir, 'snr_summary.txt')
    with open(summary_path, 'w') as f:
        f.write("SNR STRUCTURE ANALYSIS REPORT\n")
        f.write("=" * 50 + "\n\n")
        
        f.write(f"Dataset Analysis:\n")
        f.write(f"- Total keys: {results['total_keys']}\n")
        f.write(f"- Unique SNR indices: {results['unique_snr_indices']}\n")
        f.write(f"- Unique SNR dB values: {results['unique_snr_dB_values']}\n")
        f.write(f"- SNR range: {results['snr_range']['min']} to {results['snr_range']['max']} dB\n\n")
        
        f.write("SNR Mapping (Index -> dB):\n")
        for idx, snr_dB in sorted(results['snr_mapping'].items()):
            f.write(f"  {idx} -> {snr_dB} dB\n")
        f.write("\n")
        
        f.write("SNR Distribution:\n")
        for snr_dB, count in sorted(results['snr_distribution'].items()):
            f.write(f"  {snr_dB} dB: {count} samples\n")
        f.write("\n")
        
        f.write("Available SNR Levels:\n")
        f.write(f"  {results['available_snr_levels']}\n\n")
        
        f.write("Modulation-SNR Distribution:\n")
        for modulation, snr_dist in results['modulation_snr_distribution'].items():
            f.write(f"\n{modulation}:\n")
            for snr_dB, count in sorted(snr_dist.items()):
                f.write(f"  {snr_dB} dB: {count} samples\n")
    
    logger.info(f"Analysis results saved to {output_dir}")
    logger.info(f"- JSON: {json_path}")
    logger.info(f"- Summary: {summary_path}")

def main():
    """Main function"""
    # Configuration
    dataset_path = "/Users/felixsuarez/Downloads/RadComOta2.45GHz.hdf5"
    output_dir = "results/snr_analysis"
    
    try:
        # Analyze SNR structure
        results = analyze_snr_structure(dataset_path)
        
        # Save results
        save_analysis_results(results, output_dir)
        
        # Print summary
        print("\n" + "="*50)
        print("SNR ANALYSIS COMPLETED SUCCESSFULLY")
        print("="*50)
        print(f"Total keys analyzed: {results['total_keys']}")
        print(f"SNR range: {results['snr_range']['min']} to {results['snr_range']['max']} dB")
        print(f"Available SNR levels: {len(results['available_snr_levels'])}")
        print(f"Results saved to: {output_dir}")
        
    except Exception as e:
        logger.error(f"Analysis failed: {e}")
        raise

if __name__ == "__main__":
    main() 