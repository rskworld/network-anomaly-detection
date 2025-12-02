"""
Feature Engineering from Network Packets
Project by RSK World (https://rskworld.in)

This module extracts meaningful features from network packet data for anomaly detection.

Founder: Molla Samser
Designer & Tester: Rima Khatun
Contact: help@rskworld.in, support@rskworld.in
Phone: +91 93305 39277
Website: https://rskworld.in

© 2025 RSK World. All rights reserved.
Content used for educational purposes only.
"""

import pandas as pd
import numpy as np
from datetime import datetime


class NetworkFeatureEngineer:
    """
    Engineers features from network packet data.
    
    Extracts statistical, temporal, and behavioral features
    that are useful for anomaly detection.
    """
    
    def __init__(self):
        """Initialize the feature engineer."""
        self.feature_names = []
    
    def extract_statistical_features(self, df):
        """
        Extract statistical features from network flows.
        
        Args:
            df (pd.DataFrame): Network flow data
            
        Returns:
            pd.DataFrame: Statistical features
        """
        features = pd.DataFrame(index=df.index)
        
        numeric_cols = df.select_dtypes(include=[np.number]).columns
        
        for col in numeric_cols:
            # Basic statistics
            features[f'{col}_mean'] = df[col].mean()
            features[f'{col}_std'] = df[col].std()
            features[f'{col}_min'] = df[col].min()
            features[f'{col}_max'] = df[col].max()
            
            # Percentiles
            features[f'{col}_q25'] = df[col].quantile(0.25)
            features[f'{col}_q75'] = df[col].quantile(0.75)
            features[f'{col}_iqr'] = features[f'{col}_q75'] - features[f'{col}_q25']
        
        return features
    
    def extract_temporal_features(self, df, time_column=None):
        """
        Extract temporal features from network data.
        
        Args:
            df (pd.DataFrame): Network flow data
            time_column (str, optional): Name of time column
            
        Returns:
            pd.DataFrame: Temporal features
        """
        features = pd.DataFrame(index=df.index)
        
        if time_column and time_column in df.columns:
            try:
                df[time_column] = pd.to_datetime(df[time_column])
                features['hour'] = df[time_column].dt.hour
                features['day_of_week'] = df[time_column].dt.dayofweek
                features['day_of_month'] = df[time_column].dt.day
                features['month'] = df[time_column].dt.month
            except:
                pass
        
        return features
    
    def extract_flow_features(self, df):
        """
        Extract flow-based features from network packets.
        
        Common network flow features:
        - Packet count, byte count
        - Duration, protocol type
        - Source/destination ports
        - Flags and state information
        
        Args:
            df (pd.DataFrame): Network flow data
            
        Returns:
            pd.DataFrame: Flow features
        """
        features = pd.DataFrame(index=df.index)
        
        # Look for common network flow column names
        possible_columns = {
            'packet_count': ['packets', 'packet_count', 'num_packets', 'pkt_count'],
            'byte_count': ['bytes', 'byte_count', 'num_bytes', 'total_bytes'],
            'duration': ['duration', 'flow_duration', 'time', 'elapsed_time'],
            'protocol': ['protocol', 'proto', 'protocol_type'],
            'src_port': ['src_port', 'source_port', 'sport'],
            'dst_port': ['dst_port', 'dest_port', 'dport']
        }
        
        for feature_name, possible_names in possible_columns.items():
            for col in df.columns:
                if col.lower() in [name.lower() for name in possible_names]:
                    features[feature_name] = df[col]
                    break
        
        # Calculate derived features
        numeric_cols = df.select_dtypes(include=[np.number]).columns
        
        if len(numeric_cols) > 0:
            # Packet rate (if duration exists)
            if 'duration' in features.columns:
                for col in ['packet_count', 'byte_count']:
                    if col in features.columns:
                        rate_col = f'{col}_rate'
                        features[rate_col] = features[col] / (features['duration'] + 1e-6)
            
            # Ratio features
            if 'packet_count' in features.columns and 'byte_count' in features.columns:
                features['avg_packet_size'] = features['byte_count'] / (features['packet_count'] + 1e-6)
        
        return features
    
    def extract_behavioral_features(self, df):
        """
        Extract behavioral features that indicate network patterns.
        
        Args:
            df (pd.DataFrame): Network flow data
            
        Returns:
            pd.DataFrame: Behavioral features
        """
        features = pd.DataFrame(index=df.index)
        
        numeric_cols = df.select_dtypes(include=[np.number]).columns
        
        if len(numeric_cols) > 0:
            # Coefficient of variation (variability measure)
            for col in numeric_cols[:5]:  # Limit to first 5 to avoid explosion
                mean_val = df[col].mean()
                std_val = df[col].std()
                if mean_val != 0:
                    features[f'{col}_cv'] = std_val / (abs(mean_val) + 1e-6)
            
            # Skewness and kurtosis (distribution shape)
            for col in numeric_cols[:5]:
                features[f'{col}_skew'] = df[col].skew()
                features[f'{col}_kurt'] = df[col].kurtosis()
        
        return features
    
    def engineer_features(self, df, time_column=None):
        """
        Complete feature engineering pipeline.
        
        Args:
            df (pd.DataFrame): Raw network data
            time_column (str, optional): Time column name
            
        Returns:
            pd.DataFrame: Engineered features
        """
        print("[RSK World] Engineering features from network packets...")
        
        all_features = []
        
        # Extract different types of features
        flow_features = self.extract_flow_features(df)
        if not flow_features.empty:
            all_features.append(flow_features)
            print(f"[RSK World] Extracted {flow_features.shape[1]} flow features")
        
        temporal_features = self.extract_temporal_features(df, time_column)
        if not temporal_features.empty:
            all_features.append(temporal_features)
            print(f"[RSK World] Extracted {temporal_features.shape[1]} temporal features")
        
        behavioral_features = self.extract_behavioral_features(df)
        if not behavioral_features.empty:
            all_features.append(behavioral_features)
            print(f"[RSK World] Extracted {behavioral_features.shape[1]} behavioral features")
        
        # Combine all features
        if all_features:
            engineered_df = pd.concat(all_features, axis=1)
            # Fill any NaN values
            engineered_df = engineered_df.fillna(0)
            print(f"[RSK World] Total engineered features: {engineered_df.shape[1]}")
            return engineered_df
        else:
            # If no features were extracted, return original numeric columns
            print("[RSK World] No specific features extracted, using original numeric columns")
            return df.select_dtypes(include=[np.number])
    
    def get_feature_importance_scores(self, model, feature_names):
        """
        Get feature importance scores from trained model.
        
        Args:
            model: Trained model with feature_importances_ attribute
            feature_names (list): List of feature names
            
        Returns:
            pd.DataFrame: Feature importance scores
        """
        if hasattr(model, 'feature_importances_'):
            importance_df = pd.DataFrame({
                'feature': feature_names,
                'importance': model.feature_importances_
            }).sort_values('importance', ascending=False)
            return importance_df
        else:
            print("[RSK World] Model does not have feature_importances_ attribute")
            return None

