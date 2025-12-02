"""
Autoencoder for Deep Anomaly Detection
Project by RSK World (https://rskworld.in)

This module implements an autoencoder neural network for detecting anomalies
in network traffic using deep learning approach.

Founder: Molla Samser
Designer & Tester: Rima Khatun
Contact: help@rskworld.in, support@rskworld.in
Phone: +91 93305 39277
Website: https://rskworld.in

© 2025 RSK World. All rights reserved.
Content used for educational purposes only.
"""

import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, models, callbacks
from sklearn.metrics import classification_report, confusion_matrix
import os
import joblib


class AutoencoderAnomalyDetector:
    """
    Autoencoder-based anomaly detector for network traffic.
    
    Autoencoders learn to compress and reconstruct normal data.
    Anomalies have high reconstruction error, indicating they don't
    follow normal patterns.
    """
    
    def __init__(self, encoding_dim=32, learning_rate=0.001, random_state=42):
        """
        Initialize Autoencoder detector.
        
        Args:
            encoding_dim (int): Dimension of the encoding layer (bottleneck)
            learning_rate (float): Learning rate for optimizer
            random_state (int): Random state for reproducibility
        """
        self.encoding_dim = encoding_dim
        self.learning_rate = learning_rate
        self.random_state = random_state
        
        # Set random seeds for reproducibility
        np.random.seed(random_state)
        tf.random.set_seed(random_state)
        
        self.model = None
        self.encoder = None
        self.decoder = None
        self.is_fitted = False
        self.input_dim = None
        self.reconstruction_threshold = None
        
        print(f"[RSK World] Autoencoder initialized: encoding_dim={encoding_dim}, learning_rate={learning_rate}")
    
    def _build_model(self, input_dim):
        """
        Build the autoencoder architecture.
        
        Args:
            input_dim (int): Number of input features
        """
        self.input_dim = input_dim
        
        # Input layer
        input_layer = layers.Input(shape=(input_dim,))
        
        # Encoder
        encoded = layers.Dense(128, activation='relu')(input_layer)
        encoded = layers.Dense(64, activation='relu')(encoded)
        encoded = layers.Dense(self.encoding_dim, activation='relu')(encoded)
        
        # Decoder
        decoded = layers.Dense(64, activation='relu')(encoded)
        decoded = layers.Dense(128, activation='relu')(decoded)
        decoded = layers.Dense(input_dim, activation='sigmoid')(decoded)
        
        # Autoencoder model
        self.model = models.Model(input_layer, decoded)
        
        # Encoder model (for feature extraction)
        self.encoder = models.Model(input_layer, encoded)
        
        # Compile model
        optimizer = keras.optimizers.Adam(learning_rate=self.learning_rate)
        self.model.compile(optimizer=optimizer, loss='mse', metrics=['mae'])
        
        print(f"[RSK World] Autoencoder architecture built: input_dim={input_dim}, encoding_dim={self.encoding_dim}")
    
    def train(self, X_train, X_val=None, epochs=50, batch_size=32, validation_split=0.2, verbose=1):
        """
        Train the autoencoder model.
        
        Args:
            X_train (pd.DataFrame or np.ndarray): Training features
            X_val (pd.DataFrame or np.ndarray, optional): Validation features
            epochs (int): Number of training epochs
            batch_size (int): Batch size for training
            validation_split (float): Proportion of training data for validation
            verbose (int): Verbosity level
        """
        print("[RSK World] Training Autoencoder model...")
        
        # Convert to numpy if DataFrame
        if isinstance(X_train, pd.DataFrame):
            X_train = X_train.values
        
        # Build model if not already built
        if self.model is None:
            self._build_model(X_train.shape[1])
        
        # Prepare validation data
        val_data = None
        if X_val is not None:
            if isinstance(X_val, pd.DataFrame):
                X_val = X_val.values
            val_data = (X_val, X_val)
        
        # Callbacks
        early_stopping = callbacks.EarlyStopping(
            monitor='val_loss',
            patience=10,
            restore_best_weights=True,
            verbose=verbose
        )
        
        reduce_lr = callbacks.ReduceLROnPlateau(
            monitor='val_loss',
            factor=0.5,
            patience=5,
            min_lr=1e-7,
            verbose=verbose
        )
        
        # Train the model
        history = self.model.fit(
            X_train, X_train,
            epochs=epochs,
            batch_size=batch_size,
            validation_split=validation_split if X_val is None else 0.0,
            validation_data=val_data,
            callbacks=[early_stopping, reduce_lr],
            verbose=verbose,
            shuffle=True
        )
        
        # Calculate reconstruction threshold on training data
        train_reconstructions = self.model.predict(X_train, verbose=0)
        train_errors = np.mean(np.square(X_train - train_reconstructions), axis=1)
        self.reconstruction_threshold = np.percentile(train_errors, 95)  # 95th percentile
        
        self.is_fitted = True
        print(f"[RSK World] Autoencoder training complete! Threshold: {self.reconstruction_threshold:.6f}")
        
        return history
    
    def predict(self, X):
        """
        Predict anomalies in the data.
        
        Args:
            X (pd.DataFrame or np.ndarray): Features to predict
            
        Returns:
            np.ndarray: Predictions (-1 for anomaly, 1 for normal)
        """
        if not self.is_fitted:
            raise ValueError("[RSK World] Model must be trained before prediction")
        
        if isinstance(X, pd.DataFrame):
            X = X.values
        
        # Get reconstructions
        reconstructions = self.model.predict(X, verbose=0)
        
        # Calculate reconstruction errors
        errors = np.mean(np.square(X - reconstructions), axis=1)
        
        # Predict anomalies (high error = anomaly)
        predictions = np.where(errors > self.reconstruction_threshold, -1, 1)
        
        return predictions
    
    def predict_anomalies(self, X):
        """
        Predict and return binary anomaly labels (0=normal, 1=anomaly).
        
        Args:
            X (pd.DataFrame or np.ndarray): Features to predict
            
        Returns:
            np.ndarray: Binary labels (0=normal, 1=anomaly)
        """
        predictions = self.predict(X)
        anomaly_labels = (predictions == -1).astype(int)
        return anomaly_labels
    
    def get_anomaly_scores(self, X):
        """
        Get anomaly scores (reconstruction errors) for each sample.
        Higher scores indicate higher likelihood of being an anomaly.
        
        Args:
            X (pd.DataFrame or np.ndarray): Features to score
            
        Returns:
            np.ndarray: Anomaly scores (reconstruction errors)
        """
        if not self.is_fitted:
            raise ValueError("[RSK World] Model must be trained before scoring")
        
        if isinstance(X, pd.DataFrame):
            X = X.values
        
        # Get reconstructions
        reconstructions = self.model.predict(X, verbose=0)
        
        # Calculate reconstruction errors
        errors = np.mean(np.square(X - reconstructions), axis=1)
        
        return errors
    
    def get_reconstructions(self, X):
        """
        Get reconstructed data for visualization.
        
        Args:
            X (pd.DataFrame or np.ndarray): Features to reconstruct
            
        Returns:
            np.ndarray: Reconstructed features
        """
        if not self.is_fitted:
            raise ValueError("[RSK World] Model must be trained before reconstruction")
        
        if isinstance(X, pd.DataFrame):
            X = X.values
        
        reconstructions = self.model.predict(X, verbose=0)
        return reconstructions
    
    def evaluate(self, X_test, y_test=None):
        """
        Evaluate the model performance.
        
        Args:
            X_test (pd.DataFrame or np.ndarray): Test features
            y_test (np.ndarray, optional): True labels (if available)
            
        Returns:
            dict: Evaluation metrics
        """
        print("[RSK World] Evaluating Autoencoder model...")
        
        predictions = self.predict(X_test)
        anomaly_labels = self.predict_anomalies(X_test)
        scores = self.get_anomaly_scores(X_test)
        
        n_anomalies = np.sum(anomaly_labels)
        n_normal = len(anomaly_labels) - n_anomalies
        
        results = {
            'predictions': predictions,
            'anomaly_labels': anomaly_labels,
            'anomaly_scores': scores,
            'n_anomalies': n_anomalies,
            'n_normal': n_normal,
            'anomaly_rate': n_anomalies / len(anomaly_labels),
            'threshold': self.reconstruction_threshold
        }
        
        print(f"[RSK World] Detected {n_anomalies} anomalies out of {len(anomaly_labels)} samples ({results['anomaly_rate']*100:.2f}%)")
        
        # If true labels are available, calculate metrics
        if y_test is not None:
            try:
                report = classification_report(y_test, anomaly_labels, output_dict=True)
                cm = confusion_matrix(y_test, anomaly_labels)
                results['classification_report'] = report
                results['confusion_matrix'] = cm
                print("[RSK World] Classification report generated")
            except Exception as e:
                print(f"[RSK World] Could not generate classification report: {str(e)}")
        
        return results
    
    def save_model(self, filepath):
        """
        Save the trained model to disk.
        
        Args:
            filepath (str): Path to save the model (without extension)
        """
        if not self.is_fitted:
            raise ValueError("[RSK World] Model must be trained before saving")
        
        os.makedirs(os.path.dirname(filepath) if os.path.dirname(filepath) else '.', exist_ok=True)
        
        # Save Keras model
        self.model.save(f"{filepath}.h5")
        
        # Save threshold and metadata
        metadata = {
            'encoding_dim': self.encoding_dim,
            'input_dim': self.input_dim,
            'reconstruction_threshold': self.reconstruction_threshold,
            'learning_rate': self.learning_rate
        }
        joblib.dump(metadata, f"{filepath}_metadata.pkl")
        
        print(f"[RSK World] Autoencoder model saved to {filepath}.h5")
    
    def load_model(self, filepath):
        """
        Load a trained model from disk.
        
        Args:
            filepath (str): Path to the saved model (without extension)
        """
        # Load Keras model
        self.model = keras.models.load_model(f"{filepath}.h5")
        
        # Load metadata
        metadata = joblib.load(f"{filepath}_metadata.pkl")
        self.encoding_dim = metadata['encoding_dim']
        self.input_dim = metadata['input_dim']
        self.reconstruction_threshold = metadata['reconstruction_threshold']
        self.learning_rate = metadata['learning_rate']
        
        # Rebuild encoder
        self.encoder = models.Model(
            self.model.input,
            self.model.layers[2].output  # Encoding layer
        )
        
        self.is_fitted = True
        print(f"[RSK World] Autoencoder model loaded from {filepath}.h5")

