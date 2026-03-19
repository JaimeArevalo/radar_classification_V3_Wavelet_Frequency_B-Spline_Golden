#!/usr/bin/env python3
"""
SNR Analysis Pipeline for Radar Classification
Automated pipeline to analyze SNR structure and evaluate model performance
"""

import os
import sys
import subprocess
import time
import logging
from pathlib import Path

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

def run_command(command, description):
    """
    Run a command and handle errors
    
    Args:
        command (str): Command to run
        description (str): Description of what the command does
    """
    logger.info(f"Running: {description}")
    logger.info(f"Command: {command}")
    
    try:
        result = subprocess.run(
            command, 
            shell=True, 
            check=True, 
            capture_output=True, 
            text=True
        )
        logger.info(f"✅ {description} completed successfully")
        if result.stdout:
            logger.info(f"Output: {result.stdout.strip()}")
        return True
    except subprocess.CalledProcessError as e:
        logger.error(f"❌ {description} failed")
        logger.error(f"Error: {e.stderr}")
        return False

def check_output_files():
    """Check that all expected output files were created"""
    logger.info("Checking output files...")
    
    expected_files = [
        "results/snr_analysis/snr_analysis.json",
        "results/snr_analysis/snr_summary.txt",
        "results/snr_analysis/snr_performance.csv",
        "results/snr_analysis/snr_performance.json",
        "results/snr_analysis/snr_vs_accuracy.png",
        "results/snr_analysis/latex_table.txt"
    ]
    
    missing_files = []
    for file_path in expected_files:
        if os.path.exists(file_path):
            size = os.path.getsize(file_path)
            logger.info(f"✅ {file_path} ({size} bytes)")
        else:
            logger.warning(f"❌ {file_path} - MISSING")
            missing_files.append(file_path)
    
    if missing_files:
        logger.warning(f"Missing {len(missing_files)} files: {missing_files}")
        return False
    else:
        logger.info("✅ All expected output files created successfully")
        return True

def print_summary():
    """Print final summary of the analysis"""
    print("\n" + "="*80)
    print("🎯 SNR ANALYSIS PIPELINE COMPLETED")
    print("="*80)
    
    # Check if results exist
    results_dir = "results/snr_analysis"
    if os.path.exists(results_dir):
        print(f"📁 Results directory: {results_dir}")
        
        # List files
        files = os.listdir(results_dir)
        print(f"📊 Generated {len(files)} output files:")
        for file in sorted(files):
            file_path = os.path.join(results_dir, file)
            size = os.path.getsize(file_path)
            print(f"   • {file} ({size} bytes)")
        
        # Try to read summary
        summary_path = os.path.join(results_dir, "snr_summary.txt")
        if os.path.exists(summary_path):
            print(f"\n📋 Analysis Summary:")
            with open(summary_path, 'r') as f:
                lines = f.readlines()
                for line in lines[:10]:  # Show first 10 lines
                    print(f"   {line.rstrip()}")
        
        # Try to read performance results
        csv_path = os.path.join(results_dir, "snr_performance.csv")
        if os.path.exists(csv_path):
            import pandas as pd
            try:
                df = pd.read_csv(csv_path)
                valid_results = df[df['error'].isna() & (df['samples_count'] > 0)]
                if not valid_results.empty:
                    best_snr = valid_results.loc[valid_results['accuracy'].idxmax()]
                    worst_snr = valid_results.loc[valid_results['accuracy'].idxmin()]
                    
                    print(f"\n🏆 Performance Summary:")
                    print(f"   Best SNR: {best_snr['snr_level']} dB (Accuracy: {best_snr['accuracy']:.4f})")
                    print(f"   Worst SNR: {worst_snr['snr_level']} dB (Accuracy: {worst_snr['accuracy']:.4f})")
                    print(f"   Evaluated {len(valid_results)} SNR levels")
            except Exception as e:
                logger.warning(f"Could not read performance results: {e}")
    
    print(f"\n📈 Next Steps:")
    print(f"   1. Review results in {results_dir}")
    print(f"   2. Use latex_table.txt for your paper")
    print(f"   3. Analyze snr_vs_accuracy.png for trends")
    print(f"   4. Check snr_performance.csv for detailed metrics")
    
    print(f"\n🎉 Pipeline completed successfully!")

def main():
    """Main pipeline function"""
    start_time = time.time()
    
    print("🚀 Starting SNR Analysis Pipeline")
    print("="*50)
    
    # Step 1: Analyze SNR structure
    logger.info("STEP 1: Analyzing SNR structure")
    success1 = run_command(
        "python scripts/snr_structure_analysis.py",
        "SNR structure analysis"
    )
    
    if not success1:
        logger.error("❌ SNR structure analysis failed. Stopping pipeline.")
        return False
    
    # Step 2: Evaluate model performance by SNR
    logger.info("STEP 2: Evaluating model performance by SNR")
    success2 = run_command(
        "python scripts/evaluate_model_snr.py",
        "SNR model evaluation"
    )
    
    if not success2:
        logger.error("❌ SNR model evaluation failed. Stopping pipeline.")
        return False
    
    # Step 3: Verify outputs
    logger.info("STEP 3: Verifying output files")
    success3 = check_output_files()
    
    if not success3:
        logger.warning("⚠️ Some output files are missing")
    
    # Step 4: Print summary
    logger.info("STEP 4: Generating final summary")
    print_summary()
    
    # Calculate total time
    total_time = time.time() - start_time
    logger.info(f"⏱️ Total pipeline time: {total_time:.2f} seconds ({total_time/60:.2f} minutes)")
    
    return success1 and success2

if __name__ == "__main__":
    try:
        success = main()
        if success:
            print("\n✅ SNR Analysis Pipeline completed successfully!")
            sys.exit(0)
        else:
            print("\n❌ SNR Analysis Pipeline failed!")
            sys.exit(1)
    except Exception as e:
        logger.error(f"Pipeline failed with exception: {e}")
        print(f"\n💥 Pipeline failed with exception: {e}")
        sys.exit(1) 