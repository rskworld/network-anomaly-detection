"""
Network Flow Data Preprocessing Module
Project by RSK World (https://rskworld.in)

This module handles loading, cleaning, and preprocessing of network traffic data.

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
from sklearn.preprocessing import StandardScaler, MinMaxScaler
from sklearn.model_selection import train_test_split
import warnings
warnings.filterwarnings('ignore')


class NetworkDataPreprocessor:
    """
    Preprocesses network traffic data for anomaly detection.
    
    Handles:
    - Data loading and validation
    - Missing value imputation
    - Feature normalization
    - Train-test splitting
    """
    
    def __init__(self, normalize=True, handle_missing='mean', random_state=42):
        """
        Initialize the preprocessor.
        
        Args:
            normalize (bool): Whether to normalize features
            handle_missing (str): Strategy for handling missing values ('mean', 'median', 'drop')
            random_state (int): Random state for reproducibility
        """
        self.normalize = normalize
        self.handle_missing = handle_missing
        self.random_state = random_state
        self.scaler = None
        self.feature_columns = None
        
    def load_data(self, file_path):
        """
        Load network traffic data from CSV file.
        
        Args:
            file_path (str): Path to the CSV file
            
        Returns:
            pd.DataFrame: Loaded network traffic data
        """
        try:
            df = pd.read_csv(file_path)
            print(f"[RSK World] Data loaded successfully: {df.shape[0]} rows, {df.shape[1]} columns")
            return df
        except Exception as e:
            print(f"[RSK World] Error loading data: {str(e)}")
            raise
    
    def clean_data(self, df):
        """
        Clean the network traffic data.
        
        Args:
            df (pd.DataFrame): Raw network traffic data
            
        Returns:
            pd.DataFrame: Cleaned data
        """
        print("[RSK World] Cleaning network traffic data...")
        
        # Remove duplicate rows
        initial_rows = len(df)
        df = df.drop_duplicates()
        removed = initial_rows - len(df)
        if removed > 0:
            print(f"[RSK World] Removed {removed} duplicate rows")
        
        # Handle missing values
        missing_count = df.isnull().sum().sum()
        if missing_count > 0:
            print(f"[RSK World] Found {missing_count} missing values")
            
            if self.handle_missing == 'mean':
                df = df.fillna(df.mean(numeric_only=True))
            elif self.handle_missing == 'median':
                df = df.fillna(df.median(numeric_only=True))
            elif self.handle_missing == 'drop':
                df = df.dropna()
            print(f"[RSK World] Handled missing values using '{self.handle_missing}' strategy")
        
        # Remove infinite values
        df = df.replace([np.inf, -np.inf], np.nan)
        df = df.fillna(df.mean(numeric_only=True))
        
        print(f"[RSK World] Data cleaning complete: {df.shape[0]} rows, {df.shape[1]} columns")
        return df
    
    def prepare_features(self, df, target_column=None):
        """
        Prepare features for machine learning.
        
        Args:
            df (pd.DataFrame): Cleaned network traffic data
            target_column (str): Name of target column (if exists)
            
        Returns:
            tuple: (X, y) where X is features and y is target (if exists)
        """
        print("[RSK World] Preparing features...")
        
        # Select numeric columns
        numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
        
        if target_column and target_column in df.columns:
            X = df[numeric_cols].drop(columns=[target_column], errors='ignore')
            y = df[target_column] if target_column in df.columns else None
        else:
            X = df[numeric_cols]
            y = None
        
        self.feature_columns = X.columns.tolist()
        print(f"[RSK World] Selected {len(self.feature_columns)} features")
        
        return X, y
    
    def normalize_features(self, X_train, X_test=None):
        """
        Normalize features using StandardScaler.
        
        Args:
            X_train (pd.DataFrame): Training features
            X_test (pd.DataFrame, optional): Test features
            
        Returns:
            tuple: Normalized (X_train, X_test)
        """
        if not self.normalize:
            return X_train, X_test
        
        print("[RSK World] Normalizing features...")
        self.scaler = StandardScaler()
        X_train_scaled = pd.DataFrame(
            self.scaler.fit_transform(X_train),
            columns=X_train.columns,
            index=X_train.index
        )
        
        if X_test is not None:
            X_test_scaled = pd.DataFrame(
                self.scaler.transform(X_test),
                columns=X_test.columns,
                index=X_test.index
            )
            return X_train_scaled, X_test_scaled
        
        return X_train_scaled, None
    
    def split_data(self, X, y=None, test_size=0.2):
        """
        Split data into train and test sets.
        
        Args:
            X (pd.DataFrame): Features
            y (pd.Series, optional): Target variable
            test_size (float): Proportion of test set
            
        Returns:
            tuple: (X_train, X_test, y_train, y_test)
        """
        print(f"[RSK World] Splitting data (test_size={test_size})...")
        
        if y is not None:
            X_train, X_test, y_train, y_test = train_test_split(
                X, y, test_size=test_size, random_state=self.random_state
            )
            print(f"[RSK World] Train set: {X_train.shape[0]} samples, Test set: {X_test.shape[0]} samples")
            return X_train, X_test, y_train, y_test
        else:
            X_train, X_test = train_test_split(
                X, test_size=test_size, random_state=self.random_state
            )
            print(f"[RSK World] Train set: {X_train.shape[0]} samples, Test set: {X_test.shape[0]} samples")
            return X_train, X_test, None, None
    
    def preprocess(self, file_path, target_column=None, test_size=0.2):
        """
        Complete preprocessing pipeline.
        
        Args:
            file_path (str): Path to data file
            target_column (str, optional): Target column name
            test_size (float): Test set proportion
            
        Returns:
            tuple: (X_train, X_test, y_train, y_test, feature_names)
        """
        # Load data
        df = self.load_data(file_path)
        
        # Clean data
        df = self.clean_data(df)
        
        # Prepare features
        X, y = self.prepare_features(df, target_column)
        
        # Split data
        X_train, X_test, y_train, y_test = self.split_data(X, y, test_size)
        
        # Normalize features
        X_train, X_test = self.normalize_features(X_train, X_test)
        
        print("[RSK World] Preprocessing complete!")
        return X_train, X_test, y_train, y_test, self.feature_columns

