"""
Anomaly Clustering and Grouping Module
Project by RSK World (https://rskworld.in)

This module groups similar anomalies together to identify
patterns and types of network attacks or issues.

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
from sklearn.cluster import DBSCAN, KMeans
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler


class AnomalyClustering:
    """
    Clusters anomalies to identify patterns and types.
    
    Helps identify:
    - Different types of attacks
    - Recurring anomaly patterns
    - Anomaly severity levels
    - Temporal patterns
    """
    
    def __init__(self, method='dbscan', n_clusters=None):
        """
        Initialize anomaly clustering.
        
        Args:
            method (str): Clustering method ('dbscan', 'kmeans')
            n_clusters (int, optional): Number of clusters for KMeans
        """
        self.method = method
        self.n_clusters = n_clusters
        self.scaler = StandardScaler()
        self.clusterer = None
        self.labels_ = None
        print(f"[RSK World] Anomaly clustering initialized: method={method}")
    
    def fit_predict(self, X_anomalies, eps=0.5, min_samples=5):
        """
        Cluster anomalies.
        
        Args:
            X_anomalies (pd.DataFrame): Anomalous samples
            eps (float): Epsilon for DBSCAN
            min_samples (int): Minimum samples for DBSCAN
            
        Returns:
            np.ndarray: Cluster labels
        """
        print(f"[RSK World] Clustering {len(X_anomalies)} anomalies...")
        
        if isinstance(X_anomalies, pd.DataFrame):
            X = X_anomalies.values
        else:
            X = X_anomalies
        
        # Scale features
        X_scaled = self.scaler.fit_transform(X)
        
        # Apply clustering
        if self.method == 'dbscan':
            self.clusterer = DBSCAN(eps=eps, min_samples=min_samples)
            labels = self.clusterer.fit_predict(X_scaled)
        elif self.method == 'kmeans':
            if self.n_clusters is None:
                # Estimate number of clusters
                self.n_clusters = min(10, max(2, len(X_anomalies) // 10))
            self.clusterer = KMeans(n_clusters=self.n_clusters, random_state=42)
            labels = self.clusterer.fit_predict(X_scaled)
        else:
            raise ValueError(f"[RSK World] Unknown clustering method: {self.method}")
        
        self.labels_ = labels
        
        n_clusters = len(set(labels)) - (1 if -1 in labels else 0)
        n_noise = list(labels).count(-1)
        
        print(f"[RSK World] Found {n_clusters} clusters, {n_noise} noise points")
        
        return labels
    
    def get_cluster_summary(self, X_anomalies, labels):
        """
        Get summary statistics for each cluster.
        
        Args:
            X_anomalies (pd.DataFrame): Anomalous samples
            labels (np.ndarray): Cluster labels
            
        Returns:
            pd.DataFrame: Cluster summary
        """
        if isinstance(X_anomalies, pd.DataFrame):
            X = X_anomalies
            feature_names = X.columns.tolist()
        else:
            X = pd.DataFrame(X_anomalies)
            feature_names = [f'feature_{i}' for i in range(X.shape[1])]
        
        X_with_labels = X.copy()
        X_with_labels['cluster'] = labels
        
        cluster_summaries = []
        
        for cluster_id in sorted(set(labels)):
            if cluster_id == -1:
                cluster_name = 'Noise'
            else:
                cluster_name = f'Cluster {cluster_id}'
            
            cluster_data = X_with_labels[X_with_labels['cluster'] == cluster_id]
            
            summary = {
                'cluster_id': cluster_id,
                'cluster_name': cluster_name,
                'size': len(cluster_data),
                'percentage': len(cluster_data) / len(X_anomalies) * 100
            }
            
            # Add mean values for top features
            for col in feature_names[:5]:  # Top 5 features
                if col in cluster_data.columns:
                    summary[f'{col}_mean'] = cluster_data[col].mean()
            
            cluster_summaries.append(summary)
        
        return pd.DataFrame(cluster_summaries)
    
    def analyze_cluster_patterns(self, X_anomalies, labels, feature_names=None):
        """
        Analyze patterns within each cluster.
        
        Args:
            X_anomalies (pd.DataFrame): Anomalous samples
            labels (np.ndarray): Cluster labels
            feature_names (list, optional): Feature names
            
        Returns:
            dict: Pattern analysis for each cluster
        """
        print("[RSK World] Analyzing cluster patterns...")
        
        if isinstance(X_anomalies, pd.DataFrame):
            X = X_anomalies
            if feature_names is None:
                feature_names = X.columns.tolist()
        else:
            X = pd.DataFrame(X_anomalies)
            if feature_names is None:
                feature_names = [f'feature_{i}' for i in range(X.shape[1])]
        
        patterns = {}
        
        for cluster_id in sorted(set(labels)):
            if cluster_id == -1:
                continue
            
            cluster_data = X[labels == cluster_id]
            
            # Calculate statistics
            cluster_mean = cluster_data.mean()
            cluster_std = cluster_data.std()
            
            # Identify distinguishing features (high variance)
            high_variance_features = cluster_std.nlargest(5).index.tolist()
            
            patterns[cluster_id] = {
                'size': len(cluster_data),
                'mean_values': cluster_mean.to_dict(),
                'std_values': cluster_std.to_dict(),
                'distinguishing_features': high_variance_features,
                'characteristics': self._describe_cluster(cluster_data, feature_names)
            }
        
        print(f"[RSK World] Pattern analysis complete for {len(patterns)} clusters")
        return patterns
    
    def _describe_cluster(self, cluster_data, feature_names):
        """Generate human-readable description of cluster characteristics."""
        characteristics = []
        
        for col in feature_names[:10]:  # Top 10 features
            if col in cluster_data.columns:
                mean_val = cluster_data[col].mean()
                std_val = cluster_data[col].std()
                characteristics.append(
                    f"{col}: mean={mean_val:.2f}, std={std_val:.2f}"
                )
        
        return "; ".join(characteristics)

