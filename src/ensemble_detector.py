"""
Ensemble Anomaly Detection Module
Project by RSK World (https://rskworld.in)

This module combines Isolation Forest and Autoencoder models
for improved anomaly detection using ensemble methods.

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
from sklearn.metrics import classification_report, confusion_matrix
from src.isolation_forest import IsolationForestAnomalyDetector
from src.autoencoder import AutoencoderAnomalyDetector


class EnsembleAnomalyDetector:
    """
    Ensemble anomaly detector combining Isolation Forest and Autoencoder.
    
    Uses multiple voting strategies:
    - Majority voting
    - Weighted voting
    - Score averaging
    - Consensus-based detection
    """
    
    def __init__(self, voting_strategy='weighted', weights=None):
        """
        Initialize ensemble detector.
        
        Args:
            voting_strategy (str): 'majority', 'weighted', 'average', or 'consensus'
            weights (dict): Weights for each model {'isolation_forest': 0.5, 'autoencoder': 0.5}
        """
        self.voting_strategy = voting_strategy
        self.weights = weights or {'isolation_forest': 0.5, 'autoencoder': 0.5}
        
        self.if_model = None
        self.ae_model = None
        self.is_fitted = False
        
        print(f"[RSK World] Ensemble detector initialized: strategy={voting_strategy}")
    
    def add_models(self, if_model, ae_model):
        """
        Add trained models to ensemble.
        
        Args:
            if_model: Trained Isolation Forest model
            ae_model: Trained Autoencoder model
        """
        self.if_model = if_model
        self.ae_model = ae_model
        self.is_fitted = True
        print("[RSK World] Models added to ensemble")
    
    def predict(self, X):
        """
        Predict anomalies using ensemble method.
        
        Args:
            X (pd.DataFrame or np.ndarray): Features to predict
            
        Returns:
            np.ndarray: Ensemble predictions (-1 for anomaly, 1 for normal)
        """
        if not self.is_fitted:
            raise ValueError("[RSK World] Models must be added before prediction")
        
        # Get predictions from both models
        if_pred = self.if_model.predict(X)
        ae_pred = self.ae_model.predict(X)
        
        # Get scores
        if_scores = self.if_model.get_anomaly_scores(X)
        ae_scores = self.ae_model.get_anomaly_scores(X)
        
        # Normalize scores to [0, 1] range
        if_scores_norm = self._normalize_scores(if_scores)
        ae_scores_norm = self._normalize_scores(ae_scores)
        
        if self.voting_strategy == 'majority':
            # Majority voting
            ensemble_pred = np.where(
                (if_pred == -1).astype(int) + (ae_pred == -1).astype(int) >= 1,
                -1, 1
            )
        
        elif self.voting_strategy == 'weighted':
            # Weighted voting based on scores
            weighted_score = (
                self.weights['isolation_forest'] * if_scores_norm +
                self.weights['autoencoder'] * ae_scores_norm
            )
            threshold = 0.5
            ensemble_pred = np.where(weighted_score > threshold, -1, 1)
        
        elif self.voting_strategy == 'average':
            # Average of normalized scores
            avg_score = (if_scores_norm + ae_scores_norm) / 2
            threshold = 0.5
            ensemble_pred = np.where(avg_score > threshold, -1, 1)
        
        elif self.voting_strategy == 'consensus':
            # Both models must agree
            ensemble_pred = np.where(
                (if_pred == -1) & (ae_pred == -1),
                -1, 1
            )
        
        else:
            raise ValueError(f"[RSK World] Unknown voting strategy: {self.voting_strategy}")
        
        return ensemble_pred
    
    def _normalize_scores(self, scores):
        """Normalize scores to [0, 1] range."""
        min_score = scores.min()
        max_score = scores.max()
        if max_score - min_score == 0:
            return np.zeros_like(scores)
        return (scores - min_score) / (max_score - min_score)
    
    def get_ensemble_scores(self, X):
        """
        Get combined anomaly scores.
        
        Args:
            X (pd.DataFrame or np.ndarray): Features to score
            
        Returns:
            np.ndarray: Ensemble anomaly scores
        """
        if not self.is_fitted:
            raise ValueError("[RSK World] Models must be added before scoring")
        
        if_scores = self.if_model.get_anomaly_scores(X)
        ae_scores = self.ae_model.get_anomaly_scores(X)
        
        # Normalize scores
        if_scores_norm = self._normalize_scores(if_scores)
        ae_scores_norm = self._normalize_scores(ae_scores)
        
        # Combine scores
        ensemble_scores = (
            self.weights['isolation_forest'] * if_scores_norm +
            self.weights['autoencoder'] * ae_scores_norm
        )
        
        return ensemble_scores
    
    def evaluate(self, X_test, y_test=None):
        """
        Evaluate ensemble performance.
        
        Args:
            X_test (pd.DataFrame or np.ndarray): Test features
            y_test (np.ndarray, optional): True labels
            
        Returns:
            dict: Evaluation results
        """
        print("[RSK World] Evaluating ensemble model...")
        
        predictions = self.predict(X_test)
        anomaly_labels = (predictions == -1).astype(int)
        scores = self.get_ensemble_scores(X_test)
        
        n_anomalies = np.sum(anomaly_labels)
        n_normal = len(anomaly_labels) - n_anomalies
        
        results = {
            'predictions': predictions,
            'anomaly_labels': anomaly_labels,
            'anomaly_scores': scores,
            'n_anomalies': n_anomalies,
            'n_normal': n_normal,
            'anomaly_rate': n_anomalies / len(anomaly_labels),
            'voting_strategy': self.voting_strategy
        }
        
        print(f"[RSK World] Ensemble detected {n_anomalies} anomalies ({results['anomaly_rate']*100:.2f}%)")
        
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

