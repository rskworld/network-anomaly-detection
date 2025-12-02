"""
Anomaly Explanation and Feature Importance Module
Project by RSK World (https://rskworld.in)

This module provides explanations for detected anomalies by analyzing
which features contribute most to the anomaly score.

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
from sklearn.inspection import permutation_importance
# Optional: import shap for advanced explainability
# import shap


class AnomalyExplainer:
    """
    Explains anomalies by identifying contributing features.
    
    Provides:
    - Feature importance for anomalies
    - SHAP values for model interpretability
    - Permutation importance
    - Anomaly explanation reports
    """
    
    def __init__(self, model, feature_names):
        """
        Initialize explainer.
        
        Args:
            model: Trained anomaly detection model
            feature_names (list): List of feature names
        """
        self.model = model
        self.feature_names = feature_names
        print("[RSK World] Anomaly explainer initialized")
    
    def get_feature_importance(self, X, y_pred, top_n=10):
        """
        Get feature importance for anomaly detection.
        
        Args:
            X (pd.DataFrame): Feature data
            y_pred (np.ndarray): Predicted anomaly labels
            top_n (int): Number of top features to return
            
        Returns:
            pd.DataFrame: Feature importance scores
        """
        print("[RSK World] Computing feature importance...")
        
        if isinstance(X, pd.DataFrame):
            X = X.values
        
        # Get anomaly scores
        if hasattr(self.model, 'get_anomaly_scores'):
            scores = self.model.get_anomaly_scores(X)
        elif hasattr(self.model, 'score_samples'):
            scores = self.model.score_samples(X)
        else:
            print("[RSK World] Model does not support score_samples, using permutation importance")
            return self.get_permutation_importance(X, y_pred, top_n)
        
        # Calculate correlation between features and anomaly scores
        correlations = []
        for i, feature_name in enumerate(self.feature_names):
            if i < X.shape[1]:
                corr = np.abs(np.corrcoef(X[:, i], scores)[0, 1])
                correlations.append({
                    'feature': feature_name,
                    'importance': corr if not np.isnan(corr) else 0
                })
        
        importance_df = pd.DataFrame(correlations).sort_values('importance', ascending=False)
        
        print(f"[RSK World] Top {top_n} important features identified")
        return importance_df.head(top_n)
    
    def get_permutation_importance(self, X, y_pred, n_repeats=10, top_n=10):
        """
        Get permutation importance for features.
        
        Args:
            X (pd.DataFrame): Feature data
            y_pred (np.ndarray): Predicted labels
            n_repeats (int): Number of permutation repeats
            top_n (int): Number of top features
            
        Returns:
            pd.DataFrame: Permutation importance scores
        """
        print("[RSK World] Computing permutation importance...")
        
        if isinstance(X, pd.DataFrame):
            X = X.values
        
        # Use model's decision function or score_samples
        if hasattr(self.model, 'score_samples'):
            scoring_func = lambda X: self.model.score_samples(X)
        elif hasattr(self.model, 'decision_function'):
            scoring_func = lambda X: self.model.decision_function(X)
        else:
            print("[RSK World] Model does not support permutation importance")
            return pd.DataFrame()
        
        # Calculate permutation importance manually
        baseline_score = np.mean(scoring_func(X))
        importances = []
        
        for i, feature_name in enumerate(self.feature_names):
            if i >= X.shape[1]:
                continue
            
            feature_importances = []
            for _ in range(n_repeats):
                X_permuted = X.copy()
                np.random.shuffle(X_permuted[:, i])
                permuted_score = np.mean(scoring_func(X_permuted))
                importance = baseline_score - permuted_score
                feature_importances.append(importance)
            
            importances.append({
                'feature': feature_name,
                'importance': np.mean(feature_importances),
                'std': np.std(feature_importances)
            })
        
        importance_df = pd.DataFrame(importances).sort_values('importance', ascending=False)
        print(f"[RSK World] Permutation importance computed for {len(importances)} features")
        return importance_df.head(top_n)
    
    def explain_anomaly(self, X_anomaly, X_normal=None, top_features=5):
        """
        Explain why a specific sample is an anomaly.
        
        Args:
            X_anomaly (pd.Series or np.ndarray): Anomalous sample
            X_normal (pd.DataFrame, optional): Normal samples for comparison
            top_features (int): Number of top contributing features
            
        Returns:
            dict: Explanation dictionary
        """
        print("[RSK World] Explaining anomaly...")
        
        if isinstance(X_anomaly, pd.Series):
            X_anomaly = X_anomaly.values.reshape(1, -1)
        elif len(X_anomaly.shape) == 1:
            X_anomaly = X_anomaly.reshape(1, -1)
        
        # Get anomaly score
        if hasattr(self.model, 'get_anomaly_scores'):
            anomaly_score = self.model.get_anomaly_scores(X_anomaly)[0]
        elif hasattr(self.model, 'score_samples'):
            anomaly_score = self.model.score_samples(X_anomaly)[0]
        else:
            anomaly_score = None
        
        explanation = {
            'anomaly_score': float(anomaly_score) if anomaly_score is not None else None,
            'top_features': [],
            'feature_deviations': {}
        }
        
        # Compare with normal samples if available
        if X_normal is not None:
            if isinstance(X_normal, pd.DataFrame):
                X_normal = X_normal.values
            
            normal_mean = np.mean(X_normal, axis=0)
            normal_std = np.std(X_normal, axis=0)
            anomaly_values = X_anomaly[0]
            
            deviations = []
            for i, feature_name in enumerate(self.feature_names):
                if i < len(anomaly_values) and i < len(normal_mean):
                    if normal_std[i] > 0:
                        z_score = abs((anomaly_values[i] - normal_mean[i]) / normal_std[i])
                        deviations.append({
                            'feature': feature_name,
                            'anomaly_value': float(anomaly_values[i]),
                            'normal_mean': float(normal_mean[i]),
                            'normal_std': float(normal_std[i]),
                            'z_score': float(z_score),
                            'deviation': float(anomaly_values[i] - normal_mean[i])
                        })
            
            # Sort by z-score
            deviations.sort(key=lambda x: x['z_score'], reverse=True)
            explanation['top_features'] = deviations[:top_features]
            explanation['feature_deviations'] = {d['feature']: d for d in deviations}
        
        print(f"[RSK World] Anomaly explanation generated for {top_features} top features")
        return explanation
    
    def generate_explanation_report(self, X_anomalies, X_normal, output_file=None):
        """
        Generate a detailed explanation report for multiple anomalies.
        
        Args:
            X_anomalies (pd.DataFrame): Anomalous samples
            X_normal (pd.DataFrame): Normal samples for comparison
            output_file (str, optional): Path to save report
            
        Returns:
            str: Report text
        """
        print("[RSK World] Generating anomaly explanation report...")
        
        report_lines = [
            "=" * 80,
            "ANOMALY EXPLANATION REPORT - RSK World",
            "=" * 80,
            f"\nTotal Anomalies Analyzed: {len(X_anomalies)}",
            f"Normal Samples Used for Comparison: {len(X_normal)}",
            "\n" + "-" * 80 + "\n"
        ]
        
        for idx, (_, anomaly_row) in enumerate(X_anomalies.iterrows(), 1):
            explanation = self.explain_anomaly(anomaly_row, X_normal)
            
            report_lines.append(f"Anomaly #{idx}")
            report_lines.append("-" * 40)
            if explanation['anomaly_score'] is not None:
                report_lines.append(f"Anomaly Score: {explanation['anomaly_score']:.6f}")
            report_lines.append("\nTop Contributing Features:")
            
            for i, feature_info in enumerate(explanation['top_features'], 1):
                report_lines.append(
                    f"  {i}. {feature_info['feature']}: "
                    f"Value={feature_info['anomaly_value']:.4f}, "
                    f"Normal Mean={feature_info['normal_mean']:.4f}, "
                    f"Z-Score={feature_info['z_score']:.2f}"
                )
            
            report_lines.append("\n")
        
        report_lines.extend([
            "=" * 80,
            "Report Generated by RSK World",
            "Contact: help@rskworld.in | Website: https://rskworld.in",
            "=" * 80
        ])
        
        report_text = "\n".join(report_lines)
        
        if output_file:
            with open(output_file, 'w') as f:
                f.write(report_text)
            print(f"[RSK World] Report saved to {output_file}")
        
        return report_text

