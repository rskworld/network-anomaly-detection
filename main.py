"""
Network Traffic Anomaly Detection - Main Script
Project by RSK World (https://rskworld.in)

Main execution script for network traffic anomaly detection system.

Founder: Molla Samser
Designer & Tester: Rima Khatun
Contact: help@rskworld.in, support@rskworld.in
Phone: +91 93305 39277
Website: https://rskworld.in

© 2025 RSK World. All rights reserved.
Content used for educational purposes only.
"""

import json
import argparse
import os
import sys
import numpy as np
import pandas as pd
from pathlib import Path

# Add src to path
sys.path.append(str(Path(__file__).parent / 'src'))

from src.data_preprocessing import NetworkDataPreprocessor
from src.feature_engineering import NetworkFeatureEngineer
from src.isolation_forest import IsolationForestAnomalyDetector
from src.autoencoder import AutoencoderAnomalyDetector
from src.visualization import AnomalyVisualizer
from src.ensemble_detector import EnsembleAnomalyDetector
from src.anomaly_explainer import AnomalyExplainer
from src.threshold_optimizer import ThresholdOptimizer
from src.realtime_detector import RealTimeAnomalyDetector
from src.anomaly_clustering import AnomalyClustering


def load_config(config_path='config.json'):
    """
    Load configuration from JSON file.
    
    Args:
        config_path (str): Path to configuration file
        
    Returns:
        dict: Configuration dictionary
    """
    try:
        with open(config_path, 'r') as f:
            config = json.load(f)
        print(f"[RSK World] Configuration loaded from {config_path}")
        return config
    except FileNotFoundError:
        print(f"[RSK World] Config file not found, using default settings")
        return get_default_config()
    except Exception as e:
        print(f"[RSK World] Error loading config: {str(e)}, using default settings")
        return get_default_config()


def get_default_config():
    """Get default configuration."""
    return {
        'data': {
            'input_file': 'data/sample_network_data.csv',
            'output_dir': 'results',
            'test_size': 0.2,
            'random_state': 42
        },
        'preprocessing': {
            'normalize': True,
            'handle_missing': 'mean'
        },
        'isolation_forest': {
            'n_estimators': 100,
            'contamination': 0.1,
            'random_state': 42,
            'max_features': 1.0
        },
        'autoencoder': {
            'encoding_dim': 32,
            'epochs': 50,
            'batch_size': 32,
            'validation_split': 0.2,
            'learning_rate': 0.001
        },
        'visualization': {
            'save_plots': True,
            'plot_format': 'png',
            'dpi': 300,
            'figsize': [12, 8]
        }
    }


def create_sample_data(output_path='data/sample_network_data.csv', n_samples=1000):
    """
    Create sample network traffic data for demonstration.
    
    Args:
        output_path (str): Path to save sample data
        n_samples (int): Number of samples to generate
    """
    print(f"[RSK World] Generating sample network traffic data ({n_samples} samples)...")
    
    np.random.seed(42)
    
    # Generate normal network traffic
    n_normal = int(n_samples * 0.9)
    n_anomaly = n_samples - n_normal
    
    data = []
    
    # Normal traffic
    for i in range(n_normal):
        data.append({
            'packet_count': np.random.poisson(100),
            'byte_count': np.random.normal(10000, 2000),
            'duration': np.random.exponential(5),
            'protocol': np.random.choice([1, 6, 17]),  # TCP, UDP, ICMP
            'src_port': np.random.randint(1024, 65535),
            'dst_port': np.random.choice([80, 443, 22, 53, 3306]),
            'packet_rate': np.random.normal(20, 5),
            'byte_rate': np.random.normal(2000, 500),
            'flag_count': np.random.randint(0, 5),
            'flow_duration': np.random.exponential(10)
        })
    
    # Anomalous traffic
    for i in range(n_anomaly):
        data.append({
            'packet_count': np.random.poisson(1000),  # Much higher
            'byte_count': np.random.normal(100000, 50000),  # Much larger
            'duration': np.random.exponential(0.1),  # Very short
            'protocol': np.random.choice([1, 6, 17]),
            'src_port': np.random.randint(1, 1024),  # Unusual ports
            'dst_port': np.random.randint(1, 1024),
            'packet_rate': np.random.normal(200, 50),  # Very high rate
            'byte_rate': np.random.normal(20000, 5000),
            'flag_count': np.random.randint(10, 20),  # Many flags
            'flow_duration': np.random.exponential(0.5)
        })
    
    df = pd.DataFrame(data)
    
    # Add target column (for evaluation)
    df['is_anomaly'] = 0
    df.loc[n_normal:, 'is_anomaly'] = 1
    
    # Shuffle
    df = df.sample(frac=1, random_state=42).reset_index(drop=True)
    
    # Save
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    df.to_csv(output_path, index=False)
    print(f"[RSK World] Sample data saved to {output_path}")
    
    return df


def main():
    """Main execution function."""
    parser = argparse.ArgumentParser(description='Network Traffic Anomaly Detection - RSK World')
    parser.add_argument('--config', type=str, default='config.json', help='Path to config file')
    parser.add_argument('--generate-data', action='store_true', help='Generate sample data')
    parser.add_argument('--n-samples', type=int, default=1000, help='Number of samples for generated data')
    
    args = parser.parse_args()
    
    print("=" * 80)
    print("Network Traffic Anomaly Detection System")
    print("Project by RSK World (https://rskworld.in)")
    print("Founder: Molla Samser | Designer & Tester: Rima Khatun")
    print("=" * 80)
    
    # Load configuration
    config = load_config(args.config)
    
    # Create output directory
    output_dir = config['data'].get('output_dir', 'results')
    os.makedirs(output_dir, exist_ok=True)
    
    # Generate sample data if requested or if data doesn't exist
    data_path = config['data'].get('input_file', 'data/sample_network_data.csv')
    if args.generate_data or not os.path.exists(data_path):
        create_sample_data(data_path, args.n_samples)
    
    # Step 1: Data Preprocessing
    print("\n" + "=" * 80)
    print("STEP 1: Data Preprocessing")
    print("=" * 80)
    
    preprocessor = NetworkDataPreprocessor(
        normalize=config['preprocessing'].get('normalize', True),
        handle_missing=config['preprocessing'].get('handle_missing', 'mean'),
        random_state=config['data'].get('random_state', 42)
    )
    
    X_train, X_test, y_train, y_test, feature_names = preprocessor.preprocess(
        data_path,
        target_column='is_anomaly',
        test_size=config['data'].get('test_size', 0.2)
    )
    
    # Step 2: Feature Engineering
    print("\n" + "=" * 80)
    print("STEP 2: Feature Engineering")
    print("=" * 80)
    
    # Load original data for feature engineering
    df_original = pd.read_csv(data_path)
    feature_engineer = NetworkFeatureEngineer()
    
    # Apply feature engineering to train and test separately
    X_train_eng = feature_engineer.engineer_features(X_train)
    X_test_eng = feature_engineer.engineer_features(X_test)
    
    # Combine original and engineered features
    X_train_final = pd.concat([X_train, X_train_eng], axis=1)
    X_test_final = pd.concat([X_test, X_test_eng], axis=1)
    
    # Remove duplicate columns
    X_train_final = X_train_final.loc[:, ~X_train_final.columns.duplicated()]
    X_test_final = X_test_final.loc[:, ~X_test_final.columns.duplicated()]
    
    # Step 3: Isolation Forest
    print("\n" + "=" * 80)
    print("STEP 3: Isolation Forest Anomaly Detection")
    print("=" * 80)
    
    if_model = IsolationForestAnomalyDetector(
        n_estimators=config['isolation_forest'].get('n_estimators', 100),
        contamination=config['isolation_forest'].get('contamination', 0.1),
        random_state=config['isolation_forest'].get('random_state', 42),
        max_features=config['isolation_forest'].get('max_features', 1.0)
    )
    
    if_model.train(X_train_final)
    if_results = if_model.evaluate(X_test_final, y_test)
    
    # Save Isolation Forest model
    if_model.save_model(os.path.join(output_dir, 'isolation_forest_model.pkl'))
    
    # Step 4: Autoencoder
    print("\n" + "=" * 80)
    print("STEP 4: Autoencoder Anomaly Detection")
    print("=" * 80)
    
    ae_model = AutoencoderAnomalyDetector(
        encoding_dim=config['autoencoder'].get('encoding_dim', 32),
        learning_rate=config['autoencoder'].get('learning_rate', 0.001),
        random_state=config['data'].get('random_state', 42)
    )
    
    ae_model.train(
        X_train_final,
        epochs=config['autoencoder'].get('epochs', 50),
        batch_size=config['autoencoder'].get('batch_size', 32),
        validation_split=config['autoencoder'].get('validation_split', 0.2),
        verbose=1
    )
    
    ae_results = ae_model.evaluate(X_test_final, y_test)
    
    # Save Autoencoder model
    ae_model.save_model(os.path.join(output_dir, 'autoencoder_model'))
    
    # Step 5: Visualization
    print("\n" + "=" * 80)
    print("STEP 5: Visualization")
    print("=" * 80)
    
    visualizer = AnomalyVisualizer(
        figsize=tuple(config['visualization'].get('figsize', [12, 8])),
        dpi=config['visualization'].get('dpi', 300)
    )
    
    save_plots = config['visualization'].get('save_plots', True)
    plot_format = config['visualization'].get('plot_format', 'png')
    
    # Plot Isolation Forest results
    visualizer.plot_anomaly_scores(
        if_results['anomaly_scores'],
        if_results['anomaly_labels'],
        save_path=os.path.join(output_dir, f'if_scores.{plot_format}') if save_plots else None
    )
    
    visualizer.plot_anomaly_distribution(
        if_results['anomaly_labels'],
        save_path=os.path.join(output_dir, f'if_distribution.{plot_format}') if save_plots else None
    )
    
    # Plot Autoencoder results
    visualizer.plot_anomaly_scores(
        ae_results['anomaly_scores'],
        ae_results['anomaly_labels'],
        threshold=ae_results.get('threshold'),
        save_path=os.path.join(output_dir, f'ae_scores.{plot_format}') if save_plots else None
    )
    
    visualizer.plot_anomaly_distribution(
        ae_results['anomaly_labels'],
        save_path=os.path.join(output_dir, f'ae_distribution.{plot_format}') if save_plots else None
    )
    
    # Comparison plot
    visualizer.plot_comparison(
        if_results['anomaly_scores'],
        ae_results['anomaly_scores'],
        y_test,
        save_path=os.path.join(output_dir, f'model_comparison.{plot_format}') if save_plots else None
    )
    
    # 2D Projection
    visualizer.plot_2d_projection(
        X_test_final,
        if_results['anomaly_labels'],
        method='pca',
        save_path=os.path.join(output_dir, f'pca_projection.{plot_format}') if save_plots else None
    )
    
    # Step 6: Ensemble Detection
    print("\n" + "=" * 80)
    print("STEP 6: Ensemble Anomaly Detection")
    print("=" * 80)
    
    ensemble = EnsembleAnomalyDetector(voting_strategy='weighted', weights={'isolation_forest': 0.5, 'autoencoder': 0.5})
    ensemble.add_models(if_model, ae_model)
    ensemble_results = ensemble.evaluate(X_test_final, y_test)
    
    # Step 7: Threshold Optimization
    print("\n" + "=" * 80)
    print("STEP 7: Threshold Optimization")
    print("=" * 80)
    
    if y_test is not None:
        optimizer = ThresholdOptimizer(metric='f1', optimize_for='max')
        opt_results = optimizer.find_optimal_threshold(if_results['anomaly_scores'], y_test)
        print(f"[RSK World] Optimal threshold: {opt_results['best_threshold']:.6f}")
        print(f"[RSK World] Best F1 score: {opt_results['best_score']:.4f}")
    
    # Step 8: ROC and Precision-Recall Curves
    print("\n" + "=" * 80)
    print("STEP 8: Performance Curves")
    print("=" * 80)
    
    if y_test is not None:
        visualizer.plot_roc_curve(
            y_test,
            if_results['anomaly_scores'],
            save_path=os.path.join(output_dir, f'roc_curve.{plot_format}') if save_plots else None
        )
        
        visualizer.plot_precision_recall_curve(
            y_test,
            if_results['anomaly_scores'],
            save_path=os.path.join(output_dir, f'pr_curve.{plot_format}') if save_plots else None
        )
    
    # Step 9: Anomaly Explanation
    print("\n" + "=" * 80)
    print("STEP 9: Anomaly Explanation")
    print("=" * 80)
    
    # Get anomalies
    anomaly_indices = np.where(if_results['anomaly_labels'] == 1)[0]
    if len(anomaly_indices) > 0:
        X_anomalies = X_test_final.iloc[anomaly_indices]
        X_normal = X_test_final.iloc[np.where(if_results['anomaly_labels'] == 0)[0]]
        
        explainer = AnomalyExplainer(if_model, X_test_final.columns.tolist())
        feature_importance = explainer.get_feature_importance(X_test_final, if_results['anomaly_labels'], top_n=10)
        
        print("\n[RSK World] Top 10 Important Features for Anomaly Detection:")
        print(feature_importance.to_string(index=False))
        
        # Generate explanation report
        if len(X_anomalies) > 0 and len(X_normal) > 0:
            report_text = explainer.generate_explanation_report(
                X_anomalies.head(10),  # Limit to first 10 for demo
                X_normal,
                output_file=os.path.join(output_dir, 'anomaly_explanation_report.txt') if save_plots else None
            )
    
    # Step 10: Anomaly Clustering
    print("\n" + "=" * 80)
    print("STEP 10: Anomaly Clustering")
    print("=" * 80)
    
    if len(anomaly_indices) > 0:
        X_anomalies = X_test_final.iloc[anomaly_indices]
        clusterer = AnomalyClustering(method='dbscan', n_clusters=None)
        cluster_labels = clusterer.fit_predict(X_anomalies, eps=0.5, min_samples=3)
        
        cluster_summary = clusterer.get_cluster_summary(X_anomalies, cluster_labels)
        print("\n[RSK World] Cluster Summary:")
        print(cluster_summary.to_string(index=False))
        
        # Visualize clusters
        visualizer.plot_cluster_visualization(
            X_anomalies,
            cluster_labels,
            save_path=os.path.join(output_dir, f'anomaly_clusters.{plot_format}') if save_plots else None
        )
    
    # Save results summary
    print("\n" + "=" * 80)
    print("RESULTS SUMMARY")
    print("=" * 80)
    
    summary = {
        'isolation_forest': {
            'n_anomalies': int(if_results['n_anomalies']),
            'n_normal': int(if_results['n_normal']),
            'anomaly_rate': float(if_results['anomaly_rate'])
        },
        'autoencoder': {
            'n_anomalies': int(ae_results['n_anomalies']),
            'n_normal': int(ae_results['n_normal']),
            'anomaly_rate': float(ae_results['anomaly_rate']),
            'threshold': float(ae_results.get('threshold', 0))
        },
        'ensemble': {
            'n_anomalies': int(ensemble_results['n_anomalies']),
            'n_normal': int(ensemble_results['n_normal']),
            'anomaly_rate': float(ensemble_results['anomaly_rate']),
            'voting_strategy': ensemble_results.get('voting_strategy', 'weighted')
        }
    }
    
    if y_test is not None and 'opt_results' in locals():
        summary['threshold_optimization'] = {
            'best_threshold': float(opt_results['best_threshold']),
            'best_f1': float(opt_results['best_score']),
            'precision': float(opt_results['precision']),
            'recall': float(opt_results['recall'])
        }
    
    if y_test is not None:
        print(f"\nTrue Anomalies in Test Set: {int(y_test.sum())} ({y_test.mean()*100:.2f}%)")
    
    print(f"\nIsolation Forest Results:")
    print(f"  - Detected Anomalies: {summary['isolation_forest']['n_anomalies']}")
    print(f"  - Normal Samples: {summary['isolation_forest']['n_normal']}")
    print(f"  - Anomaly Rate: {summary['isolation_forest']['anomaly_rate']*100:.2f}%")
    
    print(f"\nAutoencoder Results:")
    print(f"  - Detected Anomalies: {summary['autoencoder']['n_anomalies']}")
    print(f"  - Normal Samples: {summary['autoencoder']['n_normal']}")
    print(f"  - Anomaly Rate: {summary['autoencoder']['anomaly_rate']*100:.2f}%")
    print(f"  - Reconstruction Threshold: {summary['autoencoder']['threshold']:.6f}")
    
    print(f"\nEnsemble Results:")
    print(f"  - Detected Anomalies: {summary['ensemble']['n_anomalies']}")
    print(f"  - Normal Samples: {summary['ensemble']['n_normal']}")
    print(f"  - Anomaly Rate: {summary['ensemble']['anomaly_rate']*100:.2f}%")
    print(f"  - Voting Strategy: {summary['ensemble']['voting_strategy']}")
    
    if 'threshold_optimization' in summary:
        print(f"\nThreshold Optimization:")
        print(f"  - Optimal Threshold: {summary['threshold_optimization']['best_threshold']:.6f}")
        print(f"  - Best F1 Score: {summary['threshold_optimization']['best_f1']:.4f}")
        print(f"  - Precision: {summary['threshold_optimization']['precision']:.4f}")
        print(f"  - Recall: {summary['threshold_optimization']['recall']:.4f}")
    
    # Save summary to JSON
    summary_path = os.path.join(output_dir, 'results_summary.json')
    with open(summary_path, 'w') as f:
        json.dump(summary, f, indent=2)
    print(f"\n[RSK World] Results summary saved to {summary_path}")
    
    print("\n" + "=" * 80)
    print("Analysis Complete! - RSK World")
    print("=" * 80)
    print(f"Results saved to: {output_dir}")
    print("Contact: help@rskworld.in | Website: https://rskworld.in")


if __name__ == '__main__':
    main()

