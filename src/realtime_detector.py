"""
Real-time Anomaly Detection Module
Project by RSK World (https://rskworld.in)

This module provides real-time anomaly detection capabilities
for streaming network traffic data.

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
from collections import deque
import time
from datetime import datetime


class RealTimeAnomalyDetector:
    """
    Real-time anomaly detector for streaming network traffic.
    
    Features:
    - Single sample prediction
    - Batch processing
    - Sliding window analysis
    - Alert generation
    - Performance monitoring
    """
    
    def __init__(self, model, threshold=None, window_size=100, alert_callback=None):
        """
        Initialize real-time detector.
        
        Args:
            model: Trained anomaly detection model
            threshold (float, optional): Anomaly threshold
            window_size (int): Size of sliding window for analysis
            alert_callback (callable, optional): Function to call when anomaly detected
        """
        self.model = model
        self.threshold = threshold
        self.window_size = window_size
        self.alert_callback = alert_callback
        
        # Sliding window buffer
        self.window_buffer = deque(maxlen=window_size)
        self.score_buffer = deque(maxlen=window_size)
        
        # Statistics
        self.total_processed = 0
        self.anomalies_detected = 0
        self.start_time = time.time()
        
        print(f"[RSK World] Real-time detector initialized: window_size={window_size}")
    
    def detect(self, sample, return_score=True):
        """
        Detect anomaly in a single sample.
        
        Args:
            sample (pd.Series, np.ndarray, or dict): Single network flow sample
            return_score (bool): Whether to return anomaly score
            
        Returns:
            dict: Detection result
        """
        # Convert sample to proper format
        if isinstance(sample, dict):
            sample_df = pd.DataFrame([sample])
        elif isinstance(sample, pd.Series):
            sample_df = pd.DataFrame([sample])
        elif isinstance(sample, np.ndarray):
            if len(sample.shape) == 1:
                sample_df = pd.DataFrame([sample])
            else:
                sample_df = pd.DataFrame(sample)
        else:
            sample_df = pd.DataFrame([sample])
        
        # Get anomaly score
        if hasattr(self.model, 'get_anomaly_scores'):
            score = self.model.get_anomaly_scores(sample_df)[0]
        elif hasattr(self.model, 'score_samples'):
            score = self.model.score_samples(sample_df)[0]
        else:
            score = None
        
        # Predict anomaly
        if hasattr(self.model, 'predict'):
            prediction = self.model.predict(sample_df)[0]
            is_anomaly = (prediction == -1)
        elif self.threshold is not None and score is not None:
            # Use threshold-based detection
            is_anomaly = score > self.threshold
        else:
            is_anomaly = False
        
        # Update statistics
        self.total_processed += 1
        if is_anomaly:
            self.anomalies_detected += 1
        
        # Update sliding window
        self.window_buffer.append(sample_df.iloc[0].to_dict())
        if score is not None:
            self.score_buffer.append(score)
        
        # Generate alert if anomaly detected
        if is_anomaly and self.alert_callback:
            alert_info = {
                'timestamp': datetime.now().isoformat(),
                'sample': sample_df.iloc[0].to_dict(),
                'score': float(score) if score is not None else None,
                'is_anomaly': bool(is_anomaly)
            }
            self.alert_callback(alert_info)
        
        result = {
            'is_anomaly': bool(is_anomaly),
            'timestamp': datetime.now().isoformat()
        }
        
        if return_score and score is not None:
            result['anomaly_score'] = float(score)
        
        return result
    
    def detect_batch(self, samples, return_scores=True):
        """
        Detect anomalies in a batch of samples.
        
        Args:
            samples (pd.DataFrame or list): Batch of samples
            return_scores (bool): Whether to return scores
            
        Returns:
            pd.DataFrame: Detection results
        """
        if isinstance(samples, list):
            samples_df = pd.DataFrame(samples)
        else:
            samples_df = samples.copy()
        
        results = []
        
        for idx, row in samples_df.iterrows():
            result = self.detect(row, return_score=return_scores)
            results.append(result)
        
        return pd.DataFrame(results)
    
    def get_window_statistics(self):
        """
        Get statistics from the sliding window.
        
        Returns:
            dict: Window statistics
        """
        if len(self.score_buffer) == 0:
            return {
                'window_size': len(self.window_buffer),
                'mean_score': None,
                'std_score': None,
                'min_score': None,
                'max_score': None
            }
        
        scores = np.array(self.score_buffer)
        
        return {
            'window_size': len(self.window_buffer),
            'mean_score': float(np.mean(scores)),
            'std_score': float(np.std(scores)),
            'min_score': float(np.min(scores)),
            'max_score': float(np.max(scores)),
            'anomaly_rate': self.anomalies_detected / max(self.total_processed, 1)
        }
    
    def get_performance_stats(self):
        """
        Get overall performance statistics.
        
        Returns:
            dict: Performance statistics
        """
        elapsed_time = time.time() - self.start_time
        
        return {
            'total_processed': self.total_processed,
            'anomalies_detected': self.anomalies_detected,
            'anomaly_rate': self.anomalies_detected / max(self.total_processed, 1),
            'processing_time': elapsed_time,
            'samples_per_second': self.total_processed / max(elapsed_time, 1),
            'window_stats': self.get_window_statistics()
        }
    
    def reset_statistics(self):
        """Reset all statistics."""
        self.total_processed = 0
        self.anomalies_detected = 0
        self.start_time = time.time()
        self.window_buffer.clear()
        self.score_buffer.clear()
        print("[RSK World] Statistics reset")

