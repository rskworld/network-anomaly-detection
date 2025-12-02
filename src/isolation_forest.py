"""
Isolation Forest Algorithm for Anomaly Detection
Project by RSK World (https://rskworld.in)

This module implements Isolation Forest algorithm for detecting anomalies
in network traffic using tree-based isolation approach.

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
from sklearn.ensemble import IsolationForest
from sklearn.metrics import classification_report, confusion_matrix
import joblib
import os


class IsolationForestAnomalyDetector:
    """
    Isolation Forest-based anomaly detector for network traffic.
    
    Isolation Forest is an unsupervised learning algorithm that isolates
    observations by randomly selecting a feature and then randomly selecting
    a split value between the maximum and minimum values of that feature.
    """
    
    def __init__(self, n_estimators=100, contamination=0.1, random_state=42, max_features=1.0):
        """
        Initialize Isolation Forest detector.
        
        Args:
            n_estimators (int): Number of trees in the forest
            contamination (float): Expected proportion of anomalies (0-0.5)
            random_state (int): Random state for reproducibility
            max_features (float): Number of features to draw for each tree
        """
        self.n_estimators = n_estimators
        self.contamination = contamination
        self.random_state = random_state
        self.max_features = max_features
        
        self.model = IsolationForest(
            n_estimators=n_estimators,
            contamination=contamination,
            random_state=random_state,
            max_features=max_features,
            n_jobs=-1
        )
        
        self.is_fitted = False
        print(f"[RSK World] Isolation Forest initialized: n_estimators={n_estimators}, contamination={contamination}")
    
    def train(self, X_train):
        """
        Train the Isolation Forest model.
        
        Args:
            X_train (pd.DataFrame or np.ndarray): Training features
        """
        print("[RSK World] Training Isolation Forest model...")
        
        # Convert to numpy if DataFrame
        if isinstance(X_train, pd.DataFrame):
            X_train = X_train.values
        
        self.model.fit(X_train)
        self.is_fitted = True
        print("[RSK World] Isolation Forest training complete!")
    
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
        
        predictions = self.model.predict(X)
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
        # Convert -1/1 to 0/1
        anomaly_labels = (predictions == -1).astype(int)
        return anomaly_labels
    
    def get_anomaly_scores(self, X):
        """
        Get anomaly scores for each sample.
        Lower scores indicate higher likelihood of being an anomaly.
        
        Args:
            X (pd.DataFrame or np.ndarray): Features to score
            
        Returns:
            np.ndarray: Anomaly scores
        """
        if not self.is_fitted:
            raise ValueError("[RSK World] Model must be trained before scoring")
        
        if isinstance(X, pd.DataFrame):
            X = X.values
        
        scores = self.model.score_samples(X)
        return scores
    
    def evaluate(self, X_test, y_test=None):
        """
        Evaluate the model performance.
        
        Args:
            X_test (pd.DataFrame or np.ndarray): Test features
            y_test (np.ndarray, optional): True labels (if available)
            
        Returns:
            dict: Evaluation metrics
        """
        print("[RSK World] Evaluating Isolation Forest model...")
        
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
            'anomaly_rate': n_anomalies / len(anomaly_labels)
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
            filepath (str): Path to save the model
        """
        if not self.is_fitted:
            raise ValueError("[RSK World] Model must be trained before saving")
        
        os.makedirs(os.path.dirname(filepath) if os.path.dirname(filepath) else '.', exist_ok=True)
        joblib.dump(self.model, filepath)
        print(f"[RSK World] Model saved to {filepath}")
    
    def load_model(self, filepath):
        """
        Load a trained model from disk.
        
        Args:
            filepath (str): Path to the saved model
        """
        self.model = joblib.load(filepath)
        self.is_fitted = True
        print(f"[RSK World] Model loaded from {filepath}")

