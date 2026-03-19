import tensorflow as tf
import numpy as np
import logging
from tensorflow import keras
from tensorflow.keras import layers, regularizers, optimizers, callbacks, Input, Sequential
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import (
    Input, Dense, Conv2D, BatchNormalization, 
    MaxPooling2D, Dropout, GlobalAveragePooling2D, AveragePooling2D
)
from sklearn.utils.class_weight import compute_class_weight

class RadarSignalClassifier:
    def __init__(self, input_shape, num_classes, use_dropout=True, dropout_rate=0.3, 
                 use_batch_norm=True, l2_rate=0.001):
        """
        Optimized Radar Signal Classifier using Frequency B-Spline wavelet features
        
        Args:
            input_shape (tuple): Shape of input data (optimized wavelet features)
            num_classes (int): Number of signal classes
            use_dropout (bool): Whether to use dropout layers
            dropout_rate (float): Dropout rate if dropout is used (reduced from 0.5 to 0.3)
            use_batch_norm (bool): Whether to use batch normalization
            l2_rate (float): L2 regularization rate
        """
        self.input_shape = input_shape
        self.num_classes = num_classes
        self.use_dropout = use_dropout
        self.dropout_rate = dropout_rate
        self.use_batch_norm = use_batch_norm
        self.l2_rate = l2_rate
        self.logger = logging.getLogger('src.model')
        
        # Build optimized model with reduced parameters
        self.model = self._build_optimized_model()
        self.model.summary(print_fn=self.logger.info)
    
    def _build_optimized_model(self):
        """
        Build optimized model with reduced parameters
        """
        model = Sequential()
        model.add(Input(shape=(self.input_shape[0],)))

        # OPTIMIZATION 1: Reduced first dense layer (128 -> 64)
        model.add(Dense(64, activation='relu', 
                       kernel_regularizer=regularizers.l2(self.l2_rate)))
        model.add(BatchNormalization())
        model.add(Dropout(self.dropout_rate))

        # OPTIMIZATION 2: Reduced second dense layer (64 -> 32)
        model.add(Dense(32, activation='relu', 
                       kernel_regularizer=regularizers.l2(self.l2_rate)))
        model.add(BatchNormalization())
        model.add(Dropout(self.dropout_rate))

        # OPTIMIZATION 3: Removed third dense layer (was 64 -> 32, now direct to output)
        # Output layer
        model.add(Dense(self.num_classes, activation='softmax'))

        # OPTIMIZATION 4: Adjusted learning rate for smaller model
        optimizer = optimizers.Adam(learning_rate=0.001)  # Increased from 0.0005
        model.compile(
            optimizer=optimizer,
            loss='sparse_categorical_crossentropy',
            metrics=['accuracy']
        )
        return model
    
    def _compute_class_weights(self, y_train):

        class_weights = compute_class_weight(
            class_weight='balanced', 
            classes=np.unique(y_train), 
            y=y_train
        )

        weights = dict(enumerate(class_weights))

        # Get class names
        if hasattr(self, 'class_names'):
            class_names = list(self.class_names) if not isinstance(self.class_names, list) else self.class_names
        else:
            class_names = [str(i) for i in range(self.num_classes)]

        try:
            # Significantly increase weights for problematic classes
            pulsed_idx = class_names.index('PULSED_Air-Ground-MTI')
            am_idx = class_names.index('AM_combined')
            bpsk_idx = class_names.index('BPSK_SATCOM')
            fmcw_idx = class_names.index('FMCW_Radar Altimeter')

            # Assign much higher weights
            weights[pulsed_idx] *= 6.0    # Higher weight for PULSED_Air-Ground-MTI
            weights[am_idx] *= 5.0        # Higher weight for AM_combined
            weights[bpsk_idx] *= 2.5      # Weight for BPSK_SATCOM
            weights[fmcw_idx] *= 2.5      # Weight for FMCW_Radar Altimeter

        except Exception as e:
            self.logger.warning(f"Could not increase weight for critical classes: {e}")

        return weights
    
    def train(self, X_train, y_train, X_val, y_val, epochs=50, batch_size=64, 
              use_class_weights=True, use_early_stopping=True, verbose=1):
        """
        Train the optimized model with advanced callbacks for stability
        
        Args:
            X_train (numpy.ndarray): Training features
            y_train (numpy.ndarray): Training labels
            X_val (numpy.ndarray): Validation features
            y_val (numpy.ndarray): Validation labels
            epochs (int): Number of training epochs
            batch_size (int): Batch size for training
            use_class_weights (bool): Whether to use class weights for imbalanced data
            use_early_stopping (bool): Whether to use early stopping
            verbose (int): Verbosity mode
        
        Returns:
            keras.callbacks.History: Training history
        """
        # Create results directory if it doesn't exist
        import os
        os.makedirs('results/models', exist_ok=True)
        
        # Setup callbacks
        callback_list = []
        
        # Early stopping with optimized parameters
        if use_early_stopping:
            early_stopping = callbacks.EarlyStopping(
                monitor='val_loss', 
                patience=10,  # Reduced from 15 for faster convergence
                restore_best_weights=True,
                min_delta=0.001
            )
            callback_list.append(early_stopping)
        
        # More aggressive learning rate reduction for smaller model
        reduce_lr = callbacks.ReduceLROnPlateau(
            monitor='val_loss', 
            factor=0.3,  # More aggressive reduction
            patience=5,  # Reduced from 8
            min_lr=1e-6,
            verbose=1
        )
        callback_list.append(reduce_lr)
        
        # Model checkpoint
        model_checkpoint = callbacks.ModelCheckpoint(
            'results/models/best_model.h5',
            save_best_only=True,
            monitor='val_loss'  # Monitor validation loss instead of accuracy
        )
        callback_list.append(model_checkpoint)
        
        # Class weights (for imbalanced data)
        class_weights = None
        if use_class_weights:
            class_weights = self._compute_class_weights(y_train)
            self.logger.info(f"Class weights: {class_weights}")
        
        # Train the model
        self.logger.info(f"Starting training for {epochs} epochs with batch size {batch_size}")
        self.logger.info(f"Model parameters: {self.model.count_params():,}")
        history = self.model.fit(
            X_train, y_train,
            validation_data=(X_val, y_val),
            epochs=epochs,
            batch_size=batch_size,
            callbacks=callback_list,
            verbose=verbose,
            class_weight=class_weights,
            shuffle=True  # Ensure shuffling for more stability
        )
        
        return history
    
    def evaluate(self, X_test, y_test):
        """
        Evaluate model performance
        
        Args:
            X_test (numpy.ndarray): Test features
            y_test (numpy.ndarray): Test labels
        
        Returns:
            tuple: (test loss, test accuracy)
        """
        self.logger.info("Evaluating model on test data")
        return self.model.evaluate(X_test, y_test)
    
    def predict(self, X):
        """
        Make predictions
        
        Args:
            X (numpy.ndarray): Input features
        
        Returns:
            numpy.ndarray: Predicted class probabilities
        """
        return self.model.predict(X)
    
    def save_model(self, filepath):
        """
        Save model to disk
        
        Args:
            filepath (str): Path to save the model
        """
        self.model.save(filepath)
        self.logger.info(f"Model saved to {filepath}")
    
    def load_model(self, filepath):
        """
        Load model from disk
        
        Args:
            filepath (str): Path to load the model from
        """
        self.model = keras.models.load_model(filepath)
        self.logger.info(f"Model loaded from {filepath}")
    
    def get_model_size_mb(self):
        """
        Get model size in MB
        
        Returns:
            float: Model size in MB
        """
        param_count = self.model.count_params()
        # Assuming float32 (4 bytes per parameter)
        size_bytes = param_count * 4
        size_mb = size_bytes / (1024 * 1024)
        return size_mb