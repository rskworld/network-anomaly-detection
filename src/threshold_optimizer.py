"""
Threshold Optimization Module
Project by RSK World (https://rskworld.in)

This module optimizes anomaly detection thresholds to maximize
performance metrics like F1-score, precision, or recall.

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
from sklearn.metrics import precision_score, recall_score, f1_score, roc_auc_score, roc_curve


class ThresholdOptimizer:
    """
    Optimizes anomaly detection thresholds for best performance.
    
    Supports multiple optimization strategies:
    - F1-score maximization
    - Precision-recall balance
    - ROC-AUC optimization
    - Custom metric optimization
    """
    
    def __init__(self, metric='f1', optimize_for='max'):
        """
        Initialize threshold optimizer.
        
        Args:
            metric (str): Metric to optimize ('f1', 'precision', 'recall', 'f2', 'roc_auc')
            optimize_for (str): 'max' or 'min'
        """
        self.metric = metric
        self.optimize_for = optimize_for
        self.best_threshold = None
        self.best_score = None
        print(f"[RSK World] Threshold optimizer initialized: metric={metric}")
    
    def find_optimal_threshold(self, scores, y_true, n_thresholds=100):
        """
        Find optimal threshold for anomaly detection.
        
        Args:
            scores (np.ndarray): Anomaly scores
            y_true (np.ndarray): True labels (0=normal, 1=anomaly)
            n_thresholds (int): Number of thresholds to test
            
        Returns:
            dict: Optimization results
        """
        print(f"[RSK World] Finding optimal threshold (testing {n_thresholds} thresholds)...")
        
        # Normalize scores to [0, 1] if needed
        scores_norm = self._normalize_scores(scores)
        
        # Generate threshold candidates
        min_score = scores_norm.min()
        max_score = scores_norm.max()
        thresholds = np.linspace(min_score, max_score, n_thresholds)
        
        best_threshold = None
        best_score = -np.inf if self.optimize_for == 'max' else np.inf
        results = []
        
        for threshold in thresholds:
            # Predict based on threshold
            y_pred = (scores_norm >= threshold).astype(int)
            
            # Calculate metrics
            precision = precision_score(y_true, y_pred, zero_division=0)
            recall = recall_score(y_true, y_pred, zero_division=0)
            f1 = f1_score(y_true, y_pred, zero_division=0)
            
            # Select metric to optimize
            if self.metric == 'f1':
                score = f1
            elif self.metric == 'precision':
                score = precision
            elif self.metric == 'recall':
                score = recall
            elif self.metric == 'f2':
                # F2 score (weights recall higher)
                score = (1 + 2**2) * (precision * recall) / (2**2 * precision + recall + 1e-6)
            elif self.metric == 'balanced':
                # Balance between precision and recall
                score = (precision + recall) / 2
            else:
                score = f1
            
            results.append({
                'threshold': threshold,
                'precision': precision,
                'recall': recall,
                'f1': f1,
                'score': score
            })
            
            # Update best threshold
            if self.optimize_for == 'max':
                if score > best_score:
                    best_score = score
                    best_threshold = threshold
            else:
                if score < best_score:
                    best_score = score
                    best_threshold = threshold
        
        self.best_threshold = best_threshold
        self.best_score = best_score
        
        results_df = pd.DataFrame(results)
        best_result = results_df.loc[results_df['score'].idxmax() if self.optimize_for == 'max' else results_df['score'].idxmin()]
        
        print(f"[RSK World] Optimal threshold found: {best_threshold:.6f}")
        print(f"[RSK World] Best {self.metric} score: {best_score:.4f}")
        print(f"[RSK World] Precision: {best_result['precision']:.4f}, Recall: {best_result['recall']:.4f}")
        
        return {
            'best_threshold': best_threshold,
            'best_score': best_score,
            'precision': best_result['precision'],
            'recall': best_result['recall'],
            'f1': best_result['f1'],
            'all_results': results_df
        }
    
    def _normalize_scores(self, scores):
        """Normalize scores to [0, 1] range."""
        min_score = scores.min()
        max_score = scores.max()
        if max_score - min_score == 0:
            return np.zeros_like(scores)
        return (scores - min_score) / (max_score - min_score)
    
    def optimize_for_precision_recall_balance(self, scores, y_true, target_precision=None, target_recall=None):
        """
        Find threshold that balances precision and recall.
        
        Args:
            scores (np.ndarray): Anomaly scores
            y_true (np.ndarray): True labels
            target_precision (float, optional): Target precision value
            target_recall (float, optional): Target recall value
            
        Returns:
            dict: Optimization results
        """
        print("[RSK World] Optimizing for precision-recall balance...")
        
        scores_norm = self._normalize_scores(scores)
        thresholds = np.linspace(scores_norm.min(), scores_norm.max(), 200)
        
        best_threshold = None
        best_balance = -np.inf
        results = []
        
        for threshold in thresholds:
            y_pred = (scores_norm >= threshold).astype(int)
            precision = precision_score(y_true, y_pred, zero_division=0)
            recall = recall_score(y_true, y_pred, zero_division=0)
            
            # Calculate balance score
            if target_precision and target_recall:
                balance = 1 - (abs(precision - target_precision) + abs(recall - target_recall)) / 2
            else:
                # Harmonic mean (F1) as balance
                balance = 2 * (precision * recall) / (precision + recall + 1e-6)
            
            results.append({
                'threshold': threshold,
                'precision': precision,
                'recall': recall,
                'balance': balance
            })
            
            if balance > best_balance:
                best_balance = balance
                best_threshold = threshold
        
        self.best_threshold = best_threshold
        
        best_result = max(results, key=lambda x: x['balance'])
        
        print(f"[RSK World] Balanced threshold: {best_threshold:.6f}")
        print(f"[RSK World] Precision: {best_result['precision']:.4f}, Recall: {best_result['recall']:.4f}")
        
        return {
            'best_threshold': best_threshold,
            'precision': best_result['precision'],
            'recall': best_result['recall'],
            'balance': best_result['balance'],
            'all_results': pd.DataFrame(results)
        }

