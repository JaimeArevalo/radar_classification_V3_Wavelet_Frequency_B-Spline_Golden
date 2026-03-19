#!/usr/bin/env python3
"""
SNR Model Evaluator for Radar Classification
Evaluates trained model performance across different SNR levels
"""

import os
import sys
import numpy as np
import pandas as pd
import json
import logging
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, confusion_matrix
from sklearn.preprocessing import LabelEncoder
import tensorflow as tf
from tensorflow import keras

# Add src to path
sys.path.append(os.path.join(os.path.dirname(__file__), '..', 'src'))
from data_loader import DataLoader

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

class SNREvaluator:
    def __init__(self, model_path, dataset_path, output_dir):
        """
        Initialize SNR Evaluator
        
        Args:
            model_path (str): Path to trained Keras model
            dataset_path (str): Path to HDF5 dataset
            output_dir (str): Output directory for results
        """
        self.model_path = model_path
        self.dataset_path = dataset_path
        self.output_dir = output_dir
        
        # Create output directory
        os.makedirs(output_dir, exist_ok=True)
        
        # Load model
        self.model = self._load_model()
        
        # Initialize data loader
        self.data_loader = DataLoader(
            train_dataset_path=dataset_path,
            samples_per_class=25,  # Use same as training
            combine_am=True,
            random_state=42
        )
        
        # Define SNR levels to evaluate
        self.snr_levels = [-10, -8, -6, -4, -2, 0, 2, 4, 6, 8, 10, 12, 14, 16, 18]
        
        # Initialize results storage
        self.results = []
        
        logger.info(f"SNR Evaluator initialized")
        logger.info(f"Model: {model_path}")
        logger.info(f"Dataset: {dataset_path}")
        logger.info(f"SNR levels to evaluate: {self.snr_levels}")
    
    def _load_model(self):
        """Load trained Keras model"""
        try:
            model = keras.models.load_model(self.model_path)
            logger.info(f"Model loaded successfully from {self.model_path}")
            logger.info(f"Model summary:")
            model.summary()
            return model
        except Exception as e:
            logger.error(f"Error loading model: {e}")
            raise
    
    def evaluate_snr_level(self, snr_level, max_samples_per_class=50):
        """
        Evaluate model performance for a specific SNR level
        
        Args:
            snr_level (float): SNR level in dB
            max_samples_per_class (int): Maximum samples per class
            
        Returns:
            dict: Evaluation results for this SNR level
        """
        logger.info(f"Evaluating SNR level: {snr_level} dB")
        
        try:
            # Load data for this SNR level
            X, y = self.data_loader.load_data_by_snr(snr_level, max_samples_per_class)
            
            if len(X) == 0:
                logger.warning(f"No data available for SNR {snr_level} dB")
                return {
                    'snr_level': snr_level,
                    'accuracy': None,
                    'precision': None,
                    'recall': None,
                    'f1_score': None,
                    'loss': None,
                    'samples_count': 0,
                    'error': 'No data available'
                }
            
            # Encode labels
            label_encoder = LabelEncoder()
            y_encoded = label_encoder.fit_transform(y)
            
            # Evaluate model
            loss, accuracy = self.model.evaluate(X, y_encoded, verbose=0)
            
            # Get predictions
            y_pred_proba = self.model.predict(X, verbose=0)
            y_pred = np.argmax(y_pred_proba, axis=1)
            
            # Calculate metrics
            precision, recall, f1, _ = precision_recall_fscore_support(
                y_encoded, y_pred, average='weighted', zero_division=0
            )
            
            # Calculate AM-specific metrics
            am_metrics = self._calculate_am_metrics(y, y_pred, label_encoder)
            
            # Store results
            result = {
                'snr_level': snr_level,
                'accuracy': float(accuracy),
                'precision': float(precision),
                'recall': float(recall),
                'f1_score': float(f1),
                'loss': float(loss),
                'samples_count': len(X),
                'am_accuracy': am_metrics['am_accuracy'],
                'am_precision': am_metrics['am_precision'],
                'am_recall': am_metrics['am_recall'],
                'am_f1': am_metrics['am_f1'],
                'error': None
            }
            
            logger.info(f"SNR {snr_level} dB - Accuracy: {accuracy:.4f}, Samples: {len(X)}")
            
            return result
            
        except Exception as e:
            logger.error(f"Error evaluating SNR {snr_level} dB: {e}")
            return {
                'snr_level': snr_level,
                'accuracy': None,
                'precision': None,
                'recall': None,
                'f1_score': None,
                'loss': None,
                'samples_count': 0,
                'am_accuracy': None,
                'am_precision': None,
                'am_recall': None,
                'am_f1': None,
                'error': str(e)
            }
    
    def _calculate_am_metrics(self, y_true, y_pred, label_encoder):
        """Calculate AM-specific metrics"""
        try:
            # Find AM class index
            am_class_name = 'AM_combined'
            if am_class_name in label_encoder.classes_:
                am_class_idx = label_encoder.transform([am_class_name])[0]
                
                # Create binary masks for AM class
                y_true_binary = (y_true == am_class_idx).astype(int)
                y_pred_binary = (y_pred == am_class_idx).astype(int)
                
                # Calculate AM-specific metrics
                am_accuracy = accuracy_score(y_true_binary, y_pred_binary)
                am_precision, am_recall, am_f1, _ = precision_recall_fscore_support(
                    y_true_binary, y_pred_binary, average='binary', zero_division=0
                )
                
                return {
                    'am_accuracy': float(am_accuracy),
                    'am_precision': float(am_precision),
                    'am_recall': float(am_recall),
                    'am_f1': float(am_f1)
                }
            else:
                return {
                    'am_accuracy': None,
                    'am_precision': None,
                    'am_recall': None,
                    'am_f1': None
                }
        except Exception as e:
            logger.warning(f"Error calculating AM metrics: {e}")
            return {
                'am_accuracy': None,
                'am_precision': None,
                'am_recall': None,
                'am_f1': None
            }
    
    def evaluate_all_snr_levels(self):
        """Evaluate model performance across all SNR levels"""
        logger.info("Starting evaluation across all SNR levels")
        
        for snr_level in self.snr_levels:
            result = self.evaluate_snr_level(snr_level)
            self.results.append(result)
        
        # Save results
        self._save_results()
        
        # Generate visualizations
        self._generate_plots()
        
        # Generate LaTeX table
        self._generate_latex_table()
        
        logger.info("SNR evaluation completed")
    
    def _save_results(self):
        """Save evaluation results to files"""
        # Save as CSV
        df = pd.DataFrame(self.results)
        csv_path = os.path.join(self.output_dir, 'snr_performance.csv')
        df.to_csv(csv_path, index=False)
        
        # Save as JSON
        json_path = os.path.join(self.output_dir, 'snr_performance.json')
        with open(json_path, 'w') as f:
            json.dump(self.results, f, indent=2)
        
        logger.info(f"Results saved to {csv_path} and {json_path}")
    
    def _generate_plots(self):
        """Generate SNR vs performance plots"""
        # Filter out results with errors
        valid_results = [r for r in self.results if r['error'] is None and r['samples_count'] > 0]
        
        if not valid_results:
            logger.warning("No valid results to plot")
            return
        
        # Create figure with subplots
        fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(15, 10))
        fig.suptitle('Model Performance vs SNR Level', fontsize=16)
        
        snr_levels = [r['snr_level'] for r in valid_results]
        
        # Plot 1: Overall Accuracy
        accuracies = [r['accuracy'] for r in valid_results]
        ax1.plot(snr_levels, accuracies, 'bo-', linewidth=2, markersize=8)
        ax1.set_xlabel('SNR (dB)')
        ax1.set_ylabel('Accuracy')
        ax1.set_title('Overall Accuracy vs SNR')
        ax1.grid(True, alpha=0.3)
        ax1.set_ylim(0, 1)
        
        # Plot 2: AM-specific Accuracy
        am_accuracies = [r['am_accuracy'] for r in valid_results if r['am_accuracy'] is not None]
        if am_accuracies:
            ax2.plot(snr_levels[:len(am_accuracies)], am_accuracies, 'ro-', linewidth=2, markersize=8)
            ax2.set_xlabel('SNR (dB)')
            ax2.set_ylabel('AM Accuracy')
            ax2.set_title('AM Signal Accuracy vs SNR')
            ax2.grid(True, alpha=0.3)
            ax2.set_ylim(0, 1)
        
        # Plot 3: Precision, Recall, F1
        precisions = [r['precision'] for r in valid_results]
        recalls = [r['recall'] for r in valid_results]
        f1_scores = [r['f1_score'] for r in valid_results]
        
        ax3.plot(snr_levels, precisions, 'go-', label='Precision', linewidth=2, markersize=8)
        ax3.plot(snr_levels, recalls, 'mo-', label='Recall', linewidth=2, markersize=8)
        ax3.plot(snr_levels, f1_scores, 'co-', label='F1-Score', linewidth=2, markersize=8)
        ax3.set_xlabel('SNR (dB)')
        ax3.set_ylabel('Score')
        ax3.set_title('Precision, Recall, F1-Score vs SNR')
        ax3.legend()
        ax3.grid(True, alpha=0.3)
        ax3.set_ylim(0, 1)
        
        # Plot 4: Loss
        losses = [r['loss'] for r in valid_results]
        ax4.plot(snr_levels, losses, 'ko-', linewidth=2, markersize=8)
        ax4.set_xlabel('SNR (dB)')
        ax4.set_ylabel('Loss')
        ax4.set_title('Loss vs SNR')
        ax4.grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        # Save plot
        plot_path = os.path.join(self.output_dir, 'snr_vs_accuracy.png')
        plt.savefig(plot_path, dpi=300, bbox_inches='tight')
        plt.close()
        
        logger.info(f"Plots saved to {plot_path}")
    
    def _generate_latex_table(self):
        """Generate LaTeX table for paper"""
        # Filter valid results
        valid_results = [r for r in self.results if r['error'] is None and r['samples_count'] > 0]
        
        if not valid_results:
            logger.warning("No valid results for LaTeX table")
            return
        
        latex_content = []
        latex_content.append("\\begin{table}[h]")
        latex_content.append("\\centering")
        latex_content.append("\\caption{Model Performance Across Different SNR Levels}")
        latex_content.append("\\label{tab:snr_performance}")
        latex_content.append("\\begin{tabular}{|c|c|c|c|c|c|}")
        latex_content.append("\\hline")
        latex_content.append("SNR (dB) & Accuracy & Precision & Recall & F1-Score & AM Accuracy \\\\")
        latex_content.append("\\hline")
        
        for result in valid_results:
            snr = result['snr_level']
            acc = f"{result['accuracy']:.4f}" if result['accuracy'] is not None else "N/A"
            prec = f"{result['precision']:.4f}" if result['precision'] is not None else "N/A"
            rec = f"{result['recall']:.4f}" if result['recall'] is not None else "N/A"
            f1 = f"{result['f1_score']:.4f}" if result['f1_score'] is not None else "N/A"
            am_acc = f"{result['am_accuracy']:.4f}" if result['am_accuracy'] is not None else "N/A"
            
            latex_content.append(f"{snr} & {acc} & {prec} & {rec} & {f1} & {am_acc} \\\\")
        
        latex_content.append("\\hline")
        latex_content.append("\\end{tabular}")
        latex_content.append("\\end{table}")
        
        # Save LaTeX table
        latex_path = os.path.join(self.output_dir, 'latex_table.txt')
        with open(latex_path, 'w') as f:
            f.write('\n'.join(latex_content))
        
        logger.info(f"LaTeX table saved to {latex_path}")

def main():
    """Main function"""
    # Configuration
    model_path = "results/models/best_model.h5"
    dataset_path = "/Users/felixsuarez/Downloads/RadComOta2.45GHz.hdf5"
    output_dir = "results/snr_analysis"
    
    try:
        # Initialize evaluator
        evaluator = SNREvaluator(model_path, dataset_path, output_dir)
        
        # Run evaluation
        evaluator.evaluate_all_snr_levels()
        
        # Print summary
        print("\n" + "="*60)
        print("SNR EVALUATION COMPLETED SUCCESSFULLY")
        print("="*60)
        
        valid_results = [r for r in evaluator.results if r['error'] is None and r['samples_count'] > 0]
        if valid_results:
            best_snr = max(valid_results, key=lambda x: x['accuracy'])
            worst_snr = min(valid_results, key=lambda x: x['accuracy'])
            
            print(f"Best performance: SNR {best_snr['snr_level']} dB - Accuracy: {best_snr['accuracy']:.4f}")
            print(f"Worst performance: SNR {worst_snr['snr_level']} dB - Accuracy: {worst_snr['accuracy']:.4f}")
            print(f"Results saved to: {output_dir}")
        else:
            print("No valid results obtained")
        
    except Exception as e:
        logger.error(f"SNR evaluation failed: {e}")
        raise

if __name__ == "__main__":
    main() 