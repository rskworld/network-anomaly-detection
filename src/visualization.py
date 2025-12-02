"""
Anomaly Score Visualization Module
Project by RSK World (https://rskworld.in)

This module provides visualization functions for anomaly detection results.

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
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
import os


class AnomalyVisualizer:
    """
    Visualization tools for anomaly detection results.
    
    Provides various plots to analyze and understand
    anomaly detection performance and patterns.
    """
    
    def __init__(self, figsize=(12, 8), dpi=300, style='seaborn-v0_8'):
        """
        Initialize the visualizer.
        
        Args:
            figsize (tuple): Figure size (width, height)
            dpi (int): Resolution for saved figures
            style (str): Matplotlib style
        """
        self.figsize = figsize
        self.dpi = dpi
        plt.style.use(style)
        sns.set_palette("husl")
        print("[RSK World] Anomaly visualizer initialized")
    
    def plot_anomaly_scores(self, scores, labels=None, threshold=None, save_path=None):
        """
        Plot anomaly scores distribution.
        
        Args:
            scores (np.ndarray): Anomaly scores
            labels (np.ndarray, optional): True labels
            threshold (float, optional): Decision threshold
            save_path (str, optional): Path to save the plot
        """
        fig, axes = plt.subplots(2, 1, figsize=self.figsize)
        
        # Score distribution
        axes[0].hist(scores, bins=50, alpha=0.7, edgecolor='black')
        if threshold is not None:
            axes[0].axvline(threshold, color='r', linestyle='--', linewidth=2, label=f'Threshold: {threshold:.4f}')
        axes[0].set_xlabel('Anomaly Score', fontsize=12)
        axes[0].set_ylabel('Frequency', fontsize=12)
        axes[0].set_title('Anomaly Score Distribution - RSK World', fontsize=14, fontweight='bold')
        axes[0].legend()
        axes[0].grid(True, alpha=0.3)
        
        # Score over time/index
        axes[1].plot(scores, alpha=0.6, linewidth=1)
        if threshold is not None:
            axes[1].axhline(threshold, color='r', linestyle='--', linewidth=2, label=f'Threshold: {threshold:.4f}')
        if labels is not None:
            anomaly_indices = np.where(labels == 1)[0]
            axes[1].scatter(anomaly_indices, scores[anomaly_indices], 
                          color='red', s=50, alpha=0.7, label='Anomalies', zorder=5)
        axes[1].set_xlabel('Sample Index', fontsize=12)
        axes[1].set_ylabel('Anomaly Score', fontsize=12)
        axes[1].set_title('Anomaly Scores Over Samples - RSK World', fontsize=14, fontweight='bold')
        axes[1].legend()
        axes[1].grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        if save_path:
            os.makedirs(os.path.dirname(save_path) if os.path.dirname(save_path) else '.', exist_ok=True)
            plt.savefig(save_path, dpi=self.dpi, bbox_inches='tight')
            print(f"[RSK World] Plot saved to {save_path}")
        
        plt.show()
    
    def plot_anomaly_distribution(self, labels, save_path=None):
        """
        Plot distribution of normal vs anomalous samples.
        
        Args:
            labels (np.ndarray): Anomaly labels (0=normal, 1=anomaly)
            save_path (str, optional): Path to save the plot
        """
        fig, axes = plt.subplots(1, 2, figsize=self.figsize)
        
        # Count plot
        counts = pd.Series(labels).value_counts().sort_index()
        axes[0].bar(['Normal', 'Anomaly'], [counts.get(0, 0), counts.get(1, 0)], 
                   color=['green', 'red'], alpha=0.7, edgecolor='black')
        axes[0].set_ylabel('Count', fontsize=12)
        axes[0].set_title('Anomaly Distribution - RSK World', fontsize=14, fontweight='bold')
        axes[0].grid(True, alpha=0.3, axis='y')
        
        # Pie chart
        sizes = [counts.get(0, 0), counts.get(1, 0)]
        labels_pie = ['Normal', 'Anomaly']
        colors = ['#2ecc71', '#e74c3c']
        axes[1].pie(sizes, labels=labels_pie, colors=colors, autopct='%1.1f%%',
                   startangle=90, textprops={'fontsize': 12})
        axes[1].set_title('Anomaly Proportion - RSK World', fontsize=14, fontweight='bold')
        
        plt.tight_layout()
        
        if save_path:
            os.makedirs(os.path.dirname(save_path) if os.path.dirname(save_path) else '.', exist_ok=True)
            plt.savefig(save_path, dpi=self.dpi, bbox_inches='tight')
            print(f"[RSK World] Plot saved to {save_path}")
        
        plt.show()
    
    def plot_feature_importance(self, feature_names, importances, top_n=20, save_path=None):
        """
        Plot feature importance scores.
        
        Args:
            feature_names (list): List of feature names
            importances (np.ndarray): Importance scores
            top_n (int): Number of top features to show
            save_path (str, optional): Path to save the plot
        """
        # Create DataFrame
        df = pd.DataFrame({
            'feature': feature_names,
            'importance': importances
        }).sort_values('importance', ascending=False).head(top_n)
        
        # Plot
        plt.figure(figsize=self.figsize)
        plt.barh(range(len(df)), df['importance'], color='steelblue', alpha=0.7, edgecolor='black')
        plt.yticks(range(len(df)), df['feature'])
        plt.xlabel('Importance Score', fontsize=12)
        plt.title(f'Top {top_n} Feature Importance - RSK World', fontsize=14, fontweight='bold')
        plt.gca().invert_yaxis()
        plt.grid(True, alpha=0.3, axis='x')
        
        plt.tight_layout()
        
        if save_path:
            os.makedirs(os.path.dirname(save_path) if os.path.dirname(save_path) else '.', exist_ok=True)
            plt.savefig(save_path, dpi=self.dpi, bbox_inches='tight')
            print(f"[RSK World] Plot saved to {save_path}")
        
        plt.show()
    
    def plot_2d_projection(self, X, labels, method='pca', save_path=None):
        """
        Plot 2D projection of data with anomaly labels.
        
        Args:
            X (pd.DataFrame or np.ndarray): Feature data
            labels (np.ndarray): Anomaly labels (0=normal, 1=anomaly)
            method (str): Projection method ('pca' or 'tsne')
            save_path (str, optional): Path to save the plot
        """
        if isinstance(X, pd.DataFrame):
            X = X.values
        
        print(f"[RSK World] Computing {method.upper()} projection...")
        
        # Project to 2D
        if method.lower() == 'pca':
            projector = PCA(n_components=2, random_state=42)
            X_proj = projector.fit_transform(X)
            explained_var = sum(projector.explained_variance_ratio_) * 100
            title_suffix = f' (Explained Variance: {explained_var:.1f}%)'
        elif method.lower() == 'tsne':
            projector = TSNE(n_components=2, random_state=42, perplexity=30)
            X_proj = projector.fit_transform(X)
            title_suffix = ''
        else:
            raise ValueError(f"[RSK World] Unknown projection method: {method}")
        
        # Plot
        plt.figure(figsize=self.figsize)
        
        # Plot normal points
        normal_mask = labels == 0
        plt.scatter(X_proj[normal_mask, 0], X_proj[normal_mask, 1],
                   c='green', alpha=0.5, s=20, label='Normal', edgecolors='black', linewidths=0.5)
        
        # Plot anomaly points
        anomaly_mask = labels == 1
        plt.scatter(X_proj[anomaly_mask, 0], X_proj[anomaly_mask, 1],
                   c='red', alpha=0.7, s=50, label='Anomaly', edgecolors='black', linewidths=1, marker='^')
        
        plt.xlabel(f'{method.upper()} Component 1', fontsize=12)
        plt.ylabel(f'{method.upper()} Component 2', fontsize=12)
        plt.title(f'2D {method.upper()} Projection - RSK World{title_suffix}', fontsize=14, fontweight='bold')
        plt.legend()
        plt.grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        if save_path:
            os.makedirs(os.path.dirname(save_path) if os.path.dirname(save_path) else '.', exist_ok=True)
            plt.savefig(save_path, dpi=self.dpi, bbox_inches='tight')
            print(f"[RSK World] Plot saved to {save_path}")
        
        plt.show()
    
    def plot_comparison(self, scores_if, scores_ae, labels=None, save_path=None):
        """
        Compare results from Isolation Forest and Autoencoder.
        
        Args:
            scores_if (np.ndarray): Isolation Forest scores
            scores_ae (np.ndarray): Autoencoder scores
            labels (np.ndarray, optional): True labels
            save_path (str, optional): Path to save the plot
        """
        fig, axes = plt.subplots(2, 2, figsize=(16, 12))
        
        # Normalize scores for comparison
        scores_if_norm = (scores_if - scores_if.min()) / (scores_if.max() - scores_if.min() + 1e-6)
        scores_ae_norm = (scores_ae - scores_ae.min()) / (scores_ae.max() - scores_ae.min() + 1e-6)
        
        # Isolation Forest scores
        axes[0, 0].hist(scores_if_norm, bins=50, alpha=0.7, color='blue', edgecolor='black')
        axes[0, 0].set_xlabel('Normalized Anomaly Score', fontsize=12)
        axes[0, 0].set_ylabel('Frequency', fontsize=12)
        axes[0, 0].set_title('Isolation Forest Scores - RSK World', fontsize=14, fontweight='bold')
        axes[0, 0].grid(True, alpha=0.3)
        
        # Autoencoder scores
        axes[0, 1].hist(scores_ae_norm, bins=50, alpha=0.7, color='orange', edgecolor='black')
        axes[0, 1].set_xlabel('Normalized Anomaly Score', fontsize=12)
        axes[0, 1].set_ylabel('Frequency', fontsize=12)
        axes[0, 1].set_title('Autoencoder Scores - RSK World', fontsize=14, fontweight='bold')
        axes[0, 1].grid(True, alpha=0.3)
        
        # Scatter comparison
        axes[1, 0].scatter(scores_if_norm, scores_ae_norm, alpha=0.5, s=20, edgecolors='black', linewidths=0.5)
        if labels is not None:
            anomaly_mask = labels == 1
            axes[1, 0].scatter(scores_if_norm[anomaly_mask], scores_ae_norm[anomaly_mask],
                             c='red', s=50, alpha=0.7, label='Anomalies', zorder=5, marker='^')
        axes[1, 0].set_xlabel('Isolation Forest Score', fontsize=12)
        axes[1, 0].set_ylabel('Autoencoder Score', fontsize=12)
        axes[1, 0].set_title('Score Comparison - RSK World', fontsize=14, fontweight='bold')
        axes[1, 0].legend()
        axes[1, 0].grid(True, alpha=0.3)
        
        # Correlation
        correlation = np.corrcoef(scores_if_norm, scores_ae_norm)[0, 1]
        axes[1, 1].text(0.5, 0.5, f'Correlation: {correlation:.3f}',
                       ha='center', va='center', fontsize=16, fontweight='bold',
                       bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
        axes[1, 1].set_title('Model Agreement - RSK World', fontsize=14, fontweight='bold')
        axes[1, 1].axis('off')
        
        plt.tight_layout()
        
        if save_path:
            os.makedirs(os.path.dirname(save_path) if os.path.dirname(save_path) else '.', exist_ok=True)
            plt.savefig(save_path, dpi=self.dpi, bbox_inches='tight')
            print(f"[RSK World] Plot saved to {save_path}")
        
        plt.show()
    
    def plot_confusion_matrix(self, y_true, y_pred, save_path=None):
        """
        Plot confusion matrix.
        
        Args:
            y_true (np.ndarray): True labels
            y_pred (np.ndarray): Predicted labels
            save_path (str, optional): Path to save the plot
        """
        from sklearn.metrics import confusion_matrix
        
        cm = confusion_matrix(y_true, y_pred)
        
        plt.figure(figsize=(8, 6))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', cbar=True,
                   xticklabels=['Normal', 'Anomaly'],
                   yticklabels=['Normal', 'Anomaly'])
        plt.xlabel('Predicted Label', fontsize=12)
        plt.ylabel('True Label', fontsize=12)
        plt.title('Confusion Matrix - RSK World', fontsize=14, fontweight='bold')
        
        plt.tight_layout()
        
        if save_path:
            os.makedirs(os.path.dirname(save_path) if os.path.dirname(save_path) else '.', exist_ok=True)
            plt.savefig(save_path, dpi=self.dpi, bbox_inches='tight')
            print(f"[RSK World] Plot saved to {save_path}")
        
        plt.show()
    
    def plot_roc_curve(self, y_true, scores, save_path=None):
        """
        Plot ROC curve for anomaly detection.
        
        Args:
            y_true (np.ndarray): True labels
            scores (np.ndarray): Anomaly scores
            save_path (str, optional): Path to save the plot
        """
        from sklearn.metrics import roc_curve, auc
        
        # Normalize scores
        scores_norm = (scores - scores.min()) / (scores.max() - scores.min() + 1e-6)
        
        fpr, tpr, thresholds = roc_curve(y_true, scores_norm)
        roc_auc = auc(fpr, tpr)
        
        plt.figure(figsize=self.figsize)
        plt.plot(fpr, tpr, color='darkorange', lw=2, 
                label=f'ROC curve (AUC = {roc_auc:.2f})')
        plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--', label='Random')
        plt.xlim([0.0, 1.0])
        plt.ylim([0.0, 1.05])
        plt.xlabel('False Positive Rate', fontsize=12)
        plt.ylabel('True Positive Rate', fontsize=12)
        plt.title('ROC Curve - RSK World', fontsize=14, fontweight='bold')
        plt.legend(loc="lower right")
        plt.grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        if save_path:
            os.makedirs(os.path.dirname(save_path) if os.path.dirname(save_path) else '.', exist_ok=True)
            plt.savefig(save_path, dpi=self.dpi, bbox_inches='tight')
            print(f"[RSK World] Plot saved to {save_path}")
        
        plt.show()
        
        return {'fpr': fpr, 'tpr': tpr, 'auc': roc_auc}
    
    def plot_precision_recall_curve(self, y_true, scores, save_path=None):
        """
        Plot Precision-Recall curve.
        
        Args:
            y_true (np.ndarray): True labels
            scores (np.ndarray): Anomaly scores
            save_path (str, optional): Path to save the plot
        """
        from sklearn.metrics import precision_recall_curve, auc
        
        # Normalize scores
        scores_norm = (scores - scores.min()) / (scores.max() - scores.min() + 1e-6)
        
        precision, recall, thresholds = precision_recall_curve(y_true, scores_norm)
        pr_auc = auc(recall, precision)
        
        plt.figure(figsize=self.figsize)
        plt.plot(recall, precision, color='blue', lw=2,
                label=f'PR curve (AUC = {pr_auc:.2f})')
        plt.xlabel('Recall', fontsize=12)
        plt.ylabel('Precision', fontsize=12)
        plt.title('Precision-Recall Curve - RSK World', fontsize=14, fontweight='bold')
        plt.legend(loc="lower left")
        plt.grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        if save_path:
            os.makedirs(os.path.dirname(save_path) if os.path.dirname(save_path) else '.', exist_ok=True)
            plt.savefig(save_path, dpi=self.dpi, bbox_inches='tight')
            print(f"[RSK World] Plot saved to {save_path}")
        
        plt.show()
        
        return {'precision': precision, 'recall': recall, 'auc': pr_auc}
    
    def plot_cluster_visualization(self, X_anomalies, labels, save_path=None):
        """
        Visualize anomaly clusters in 2D space.
        
        Args:
            X_anomalies (pd.DataFrame or np.ndarray): Anomalous samples
            labels (np.ndarray): Cluster labels
            save_path (str, optional): Path to save the plot
        """
        if isinstance(X_anomalies, pd.DataFrame):
            X = X_anomalies.values
        else:
            X = X_anomalies
        
        # Project to 2D using PCA
        pca = PCA(n_components=2, random_state=42)
        X_proj = pca.fit_transform(X)
        
        plt.figure(figsize=self.figsize)
        
        # Plot each cluster
        unique_labels = set(labels)
        colors = plt.cm.Spectral(np.linspace(0, 1, len(unique_labels)))
        
        for k, col in zip(unique_labels, colors):
            if k == -1:
                # Noise points
                class_member_mask = (labels == k)
                xy = X_proj[class_member_mask]
                plt.scatter(xy[:, 0], xy[:, 1], c='black', s=50, 
                           alpha=0.5, label='Noise', marker='x')
            else:
                class_member_mask = (labels == k)
                xy = X_proj[class_member_mask]
                plt.scatter(xy[:, 0], xy[:, 1], c=[col], s=50, 
                           alpha=0.7, label=f'Cluster {k}', edgecolors='black', linewidths=0.5)
        
        plt.xlabel('PCA Component 1', fontsize=12)
        plt.ylabel('PCA Component 2', fontsize=12)
        plt.title('Anomaly Clusters Visualization - RSK World', fontsize=14, fontweight='bold')
        plt.legend()
        plt.grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        if save_path:
            os.makedirs(os.path.dirname(save_path) if os.path.dirname(save_path) else '.', exist_ok=True)
            plt.savefig(save_path, dpi=self.dpi, bbox_inches='tight')
            print(f"[RSK World] Plot saved to {save_path}")
        
        plt.show()

