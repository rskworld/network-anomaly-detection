# Network Traffic Anomaly Detection - Complete Documentation

**Project by RSK World** | [Website](https://rskworld.in) | [Contact](https://rskworld.in/contact.php)

---

## Table of Contents

1. [Project Overview](#project-overview)
2. [Project Details](#project-details)
3. [Features](#features)
4. [Technologies](#technologies)
5. [Installation](#installation)
6. [Usage](#usage)
7. [Project Structure](#project-structure)
8. [How It Works](#how-it-works)
9. [Advanced Features](#advanced-features)
10. [Results](#results)
11. [Contact Information](#contact-information)
12. [License](#license)

---

## Project Overview

Anomaly detection system using unsupervised learning to identify unusual network traffic patterns.

This project implements an anomaly detection system for network traffic analysis using unsupervised machine learning algorithms. It identifies unusual patterns, potential security breaches, and network intrusions by analyzing traffic flow characteristics.

---

## Project Details

- **ID**: 4
- **Title**: Network Traffic Anomaly Detection
- **Category**: ML Projects
- **Difficulty**: Advanced
- **Version**: 1.0.0

### Links

- **Source Link**: https://github.com/rskworld/network-anomaly-detection/archive/refs/heads/main.zip
- **Demo Link**: ./network-anomaly-detection/
- **Project Image**: ./network-anomaly-detection/network-anomaly.png

### Icon Information

- **Icon**: fas fa-network-wired
- **Icon Color**: text-info

---

## Features

### Core Features

- ✅ Network flow data preprocessing - Comprehensive data cleaning and normalization
- ✅ Isolation Forest algorithm - Fast tree-based anomaly detection
- ✅ Autoencoder for deep anomaly detection - Neural network-based approach
- ✅ Feature engineering from network packets - Advanced feature extraction
- ✅ Anomaly score visualization - Multiple visualization types for analysis

### Advanced Features

- ✅ **Ensemble Detection**: Combines multiple models for improved accuracy
- ✅ **Anomaly Explanation**: Explains why samples are flagged as anomalies
- ✅ **Threshold Optimization**: Automatically finds optimal detection thresholds
- ✅ **Real-time Detection**: Process streaming network traffic in real-time
- ✅ **Anomaly Clustering**: Groups similar anomalies to identify attack patterns
- ✅ **ROC & PR Curves**: Comprehensive performance evaluation
- ✅ **Feature Importance Analysis**: Identifies most important features
- ✅ **Anomaly Reports**: Generates detailed explanation reports

---

## Technologies

- Python 3.8+
- Scikit-learn
- Isolation Forest
- Autoencoder (TensorFlow/Keras)
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Jupyter Notebook

---

## Installation

1. Clone or download this repository
2. Install required dependencies:

```bash
pip install -r requirements.txt
```

---

## Usage

### Quick Start

1. Install dependencies:
```bash
pip install -r requirements.txt
```

2. Run the main script:
```bash
# Run with default settings
python main.py

# Generate sample data and run
python main.py --generate-data

# Run with custom configuration
python main.py --config config.json
```

### Using Jupyter Notebook

Open and run `network_anomaly_detection.ipynb` for an interactive analysis:

```bash
jupyter notebook network_anomaly_detection.ipynb
```

---

## Project Structure

```
network-anomaly-detection/
├── README.md                          # Main documentation
├── DOCUMENTATION.md                   # Complete documentation (this file)
├── LICENSE                            # MIT License with RSK World details
├── requirements.txt                   # Python dependencies
├── config.json                        # Configuration file
├── main.py                            # Main execution script
├── network_anomaly_detection.ipynb   # Jupyter notebook
├── src/                               # Source code modules
│   ├── __init__.py
│   ├── data_preprocessing.py          # Data preprocessing module
│   ├── feature_engineering.py         # Feature engineering module
│   ├── isolation_forest.py            # Isolation Forest implementation
│   ├── autoencoder.py                 # Autoencoder implementation
│   ├── visualization.py               # Visualization module
│   ├── ensemble_detector.py          # Ensemble detection
│   ├── anomaly_explainer.py          # Anomaly explanation
│   ├── threshold_optimizer.py         # Threshold optimization
│   ├── realtime_detector.py          # Real-time detection
│   └── anomaly_clustering.py         # Anomaly clustering
├── data/                              # Data directory
│   └── sample_network_data.csv        # Sample data (generated)
└── results/                           # Results directory
    └── (output files will be saved here)
```

---

## How It Works

1. **Data Preprocessing**: Loads and cleans network traffic data
2. **Feature Engineering**: Extracts meaningful features from network packets
3. **Anomaly Detection**: 
   - Isolation Forest: Fast anomaly detection using tree-based approach
   - Autoencoder: Deep learning approach for complex pattern detection
   - Ensemble: Combines both models for improved performance
4. **Threshold Optimization**: Automatically finds optimal detection thresholds
5. **Anomaly Analysis**:
   - Explains which features contribute to anomalies
   - Clusters anomalies to identify patterns
   - Generates detailed reports
6. **Visualization**: Generates comprehensive plots including:
   - Anomaly score distributions
   - ROC and Precision-Recall curves
   - 2D projections
   - Cluster visualizations
   - Model comparisons

---

## Advanced Features

### 1. Ensemble Detection

Combines Isolation Forest and Autoencoder models for improved accuracy.

**Features:**
- Multiple voting strategies: majority, weighted, average, consensus
- Configurable model weights
- Better performance than individual models

**Usage:**
```python
from src.ensemble_detector import EnsembleAnomalyDetector

ensemble = EnsembleAnomalyDetector(
    voting_strategy='weighted',
    weights={'isolation_forest': 0.5, 'autoencoder': 0.5}
)
ensemble.add_models(if_model, ae_model)
results = ensemble.evaluate(X_test, y_test)
```

---

### 2. Anomaly Explanation

Explains why specific samples are flagged as anomalies.

**Features:**
- Feature importance analysis
- Z-score based deviation analysis
- Detailed explanation reports
- Permutation importance

**Usage:**
```python
from src.anomaly_explainer import AnomalyExplainer

explainer = AnomalyExplainer(model, feature_names)
importance = explainer.get_feature_importance(X, y_pred, top_n=10)
explanation = explainer.explain_anomaly(anomaly_sample, X_normal)
report = explainer.generate_explanation_report(X_anomalies, X_normal)
```

---

### 3. Threshold Optimization

Automatically finds optimal detection thresholds.

**Features:**
- F1-score maximization
- Precision-recall balance
- Custom metric optimization
- Multiple threshold strategies

**Usage:**
```python
from src.threshold_optimizer import ThresholdOptimizer

optimizer = ThresholdOptimizer(metric='f1', optimize_for='max')
results = optimizer.find_optimal_threshold(scores, y_true)
optimal_threshold = results['best_threshold']
```

---

### 4. Real-time Detection

Process streaming network traffic in real-time.

**Features:**
- Single sample prediction
- Batch processing
- Sliding window analysis
- Alert generation
- Performance monitoring

**Usage:**
```python
from src.realtime_detector import RealTimeAnomalyDetector

def alert_callback(alert_info):
    print(f"Anomaly detected: {alert_info}")

detector = RealTimeAnomalyDetector(
    model=if_model,
    threshold=0.5,
    window_size=100,
    alert_callback=alert_callback
)

result = detector.detect(sample)
stats = detector.get_performance_stats()
```

---

### 5. Anomaly Clustering

Groups similar anomalies to identify patterns and attack types.

**Features:**
- DBSCAN clustering
- K-Means clustering
- Cluster pattern analysis
- Visual cluster representation

**Usage:**
```python
from src.anomaly_clustering import AnomalyClustering

clusterer = AnomalyClustering(method='dbscan', n_clusters=None)
labels = clusterer.fit_predict(X_anomalies, eps=0.5, min_samples=5)
summary = clusterer.get_cluster_summary(X_anomalies, labels)
patterns = clusterer.analyze_cluster_patterns(X_anomalies, labels)
```

---

### 6. Performance Curves

Comprehensive performance evaluation using ROC and Precision-Recall curves.

**Features:**
- ROC curve with AUC score
- Precision-Recall curve
- Threshold analysis
- Performance comparison

**Usage:**
```python
from src.visualization import AnomalyVisualizer

visualizer = AnomalyVisualizer()
visualizer.plot_roc_curve(y_true, scores)
visualizer.plot_precision_recall_curve(y_true, scores)
```

---

### 7. Feature Importance

Identifies which features are most important for anomaly detection.

**Features:**
- Correlation-based importance
- Permutation importance
- Top feature ranking
- Feature contribution analysis

**Usage:**
```python
from src.anomaly_explainer import AnomalyExplainer

explainer = AnomalyExplainer(model, feature_names)
importance = explainer.get_feature_importance(X, y_pred, top_n=10)
perm_importance = explainer.get_permutation_importance(X, y_pred)
```

---

## Results

The system generates:

- Anomaly scores for each network flow
- Visualizations of normal vs anomalous traffic
- Classification reports and confusion matrices
- Feature importance analysis
- ROC and Precision-Recall curves
- Optimal threshold recommendations
- Anomaly explanation reports
- Cluster analysis of anomaly types
- Ensemble model predictions
- Real-time detection capabilities

### Output Files

All results are saved in the `results/` directory:

- `isolation_forest_model.pkl` - Trained Isolation Forest model
- `autoencoder_model.h5` - Trained Autoencoder model
- `autoencoder_model_metadata.pkl` - Autoencoder metadata
- `if_scores.png` - Isolation Forest score visualization
- `ae_scores.png` - Autoencoder score visualization
- `roc_curve.png` - ROC curve plot
- `pr_curve.png` - Precision-Recall curve plot
- `pca_projection.png` - 2D PCA projection
- `anomaly_clusters.png` - Cluster visualization
- `model_comparison.png` - Model comparison plot
- `anomaly_explanation_report.txt` - Detailed explanation report
- `results_summary.json` - Summary of all results

---

## Contact Information

**RSK World**

- **Founder**: Molla Samser
- **Designer & Tester**: Rima Khatun
- **Email**: help@rskworld.in, support@rskworld.in
- **Phone**: +91 93305 39277
- **Website**: https://rskworld.in
- **Contact Page**: https://rskworld.in/contact.php
- **Address**: Nutanhat, Mongolkote, Purba Burdwan, West Bengal, India, 713147

---

## License

MIT License - See LICENSE file for details.

Copyright (c) 2025 RSK World

Permission is hereby granted, free of charge, to any person obtaining a copy of this software and associated documentation files (the "Software"), to deal in the Software without restriction, including without limitation the rights to use, copy, modify, merge, publish, distribute, sublicense, and/or sell copies of the Software, and to permit persons to whom the Software is furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.

---

## Disclaimer

This project is for educational purposes only. Content used for educational purposes only.

---

© 2025 RSK World. All rights reserved.

