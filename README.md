# Network Traffic Anomaly Detection

**Project by RSK World** | [Website](https://rskworld.in) | [Contact](https://rskworld.in/contact.php)

Anomaly detection system using unsupervised learning to identify unusual network traffic patterns.

> 📖 **For complete documentation, see [DOCUMENTATION.md](DOCUMENTATION.md)**

## Overview

This project implements an anomaly detection system for network traffic analysis using unsupervised machine learning algorithms. It identifies unusual patterns, potential security breaches, and network intrusions by analyzing traffic flow characteristics.

## Features

### Core Features
- ✅ Network flow data preprocessing
- ✅ Isolation Forest algorithm
- ✅ Autoencoder for deep anomaly detection
- ✅ Feature engineering from network packets
- ✅ Anomaly score visualization

### Advanced Features
- ✅ **Ensemble Detection**: Combines multiple models for improved accuracy
- ✅ **Anomaly Explanation**: Explains why samples are flagged as anomalies
- ✅ **Threshold Optimization**: Automatically finds optimal detection thresholds
- ✅ **Real-time Detection**: Process streaming network traffic in real-time
- ✅ **Anomaly Clustering**: Groups similar anomalies to identify attack patterns
- ✅ **ROC & PR Curves**: Comprehensive performance evaluation
- ✅ **Feature Importance Analysis**: Identifies most important features
- ✅ **Anomaly Reports**: Generates detailed explanation reports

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

## Installation

1. Clone or download this repository
2. Install required dependencies:

```bash
pip install -r requirements.txt
```

## Usage

### Using Jupyter Notebook

Open and run `network_anomaly_detection.ipynb` for an interactive analysis.

### Using Python Scripts

```bash
# Run with default settings
python main.py

# Run with custom configuration
python main.py --config config.json
```

## Project Structure

```
network-anomaly-detection/
├── README.md
├── requirements.txt
├── LICENSE
├── main.py
├── config.json
├── network_anomaly_detection.ipynb
├── src/
│   ├── __init__.py
│   ├── data_preprocessing.py
│   ├── feature_engineering.py
│   ├── isolation_forest.py
│   ├── autoencoder.py
│   ├── visualization.py
│   ├── ensemble_detector.py
│   ├── anomaly_explainer.py
│   ├── threshold_optimizer.py
│   ├── realtime_detector.py
│   └── anomaly_clustering.py
├── data/
│   └── sample_network_data.csv
└── results/
    └── (output files will be saved here)
```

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

## Contact

**RSK World**
- Founder: Molla Samser
- Designer & Tester: Rima Khatun
- Email: help@rskworld.in, support@rskworld.in
- Phone: +91 93305 39277
- Website: https://rskworld.in
- Address: Nutanhat, Mongolkote, Purba Burdwan, West Bengal, India, 713147

## License

See LICENSE file for details.

## Disclaimer

This project is for educational purposes only. Content used for educational purposes only.

---

© 2025 RSK World. All rights reserved.

