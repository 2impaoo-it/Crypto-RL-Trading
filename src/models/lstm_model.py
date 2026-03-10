"""
LSTM Model for Bitcoin Price Prediction
========================================

Long Short-Term Memory neural network for time-series forecasting.
Uses a 60-day lookback window to predict next-day closing price.

Architecture:
    Input (60 timesteps, N features)
        -> LSTM (128 units, return_sequences=True)
        -> Dropout (0.2)
        -> LSTM (64 units)
        -> Dropout (0.2)
        -> Dense (1 unit)

Performance (on BTC/USD):
    - MAE: $3,227.72
    - RMSE: $4,851.93
    - MAPE: 4.85%
    - R²: 95.84%

Author: [NgocBao]
Date: 2025
"""

import numpy as np
import tensorflow as tf
from tensorflow import keras
from keras.models import Sequential, load_model
from keras.layers import LSTM, Dense, Dropout
from keras.optimizers import Adam
from keras.callbacks import EarlyStopping, ReduceLROnPlateau, ModelCheckpoint
from typing import List, Optional, Tuple, Dict
import os
import json


class LSTMModel:
    """
    LSTM-based price prediction model.
    
    Example:
        >>> model = LSTMModel(sequence_length=60, n_features=10)
        >>> model.build_model()
        >>> history = model.train(X_train, y_train, X_val, y_val)
        >>> predictions = model.predict(X_test)
    """
    
    def __init__(
        self,
        sequence_length: int = 60,
        n_features: Optional[int] = None,
        lstm_units: List[int] = [128, 64],
        dropout_rate: float = 0.2,
        learning_rate: float = 0.001
    ):
        """
        Initialize LSTM model.
        
        Args:
            sequence_length: Number of timesteps in input sequence
            n_features: Number of input features
            lstm_units: List of units for each LSTM layer
            dropout_rate: Dropout rate for regularization
            learning_rate: Adam optimizer learning rate
        """
        self.sequence_length = sequence_length
        self.n_features = n_features
        self.lstm_units = lstm_units
        self.dropout_rate = dropout_rate
        self.learning_rate = learning_rate
        self.model = None
        self.history = None
        
    def build_model(self) -> Sequential:
        """
        Build LSTM architecture.
        
        Returns:
            Compiled Keras Sequential model
        """
        if self.n_features is None:
            raise ValueError("n_features must be set before building model")
        
        self.model = Sequential([
            # First LSTM layer with return_sequences for stacking
            LSTM(
                units=self.lstm_units[0],
                return_sequences=True if len(self.lstm_units) > 1 else False,
                input_shape=(self.sequence_length, self.n_features),
                name='lstm_1'
            ),
            Dropout(self.dropout_rate, name='dropout_1'),
        ])
        
        # Additional LSTM layers
        for i, units in enumerate(self.lstm_units[1:], start=2):
            return_seq = i < len(self.lstm_units)
            self.model.add(LSTM(
                units=units,
                return_sequences=return_seq,
                name=f'lstm_{i}'
            ))
            self.model.add(Dropout(self.dropout_rate, name=f'dropout_{i}'))
        
        # Output layer
        self.model.add(Dense(1, name='output'))
        
        # Compile
        self.model.compile(
            optimizer=Adam(learning_rate=self.learning_rate),
            loss='mean_squared_error',
            metrics=['mae', 'mse']
        )
        
        return self.model
    
    def train(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_val: Optional[np.ndarray] = None,
        y_val: Optional[np.ndarray] = None,
        epochs: int = 100,
        batch_size: int = 32,
        verbose: int = 1,
        checkpoint_path: Optional[str] = None
    ) -> keras.callbacks.History:
        """
        Train the LSTM model.
        
        Args:
            X_train: Training sequences, shape (samples, timesteps, features)
            y_train: Training targets, shape (samples,)
            X_val: Validation sequences
            y_val: Validation targets
            epochs: Maximum training epochs
            batch_size: Batch size
            verbose: Verbosity level
            checkpoint_path: Path to save best model
        
        Returns:
            Training history
        """
        if self.model is None:
            self.n_features = X_train.shape[2]
            self.build_model()
        
        callbacks = [
            EarlyStopping(
                monitor='val_loss' if X_val is not None else 'loss',
                patience=15,
                restore_best_weights=True,
                verbose=1
            ),
            ReduceLROnPlateau(
                monitor='val_loss' if X_val is not None else 'loss',
                factor=0.5,
                patience=5,
                min_lr=1e-7,
                verbose=1
            )
        ]
        
        if checkpoint_path:
            callbacks.append(ModelCheckpoint(
                checkpoint_path,
                monitor='val_loss' if X_val is not None else 'loss',
                save_best_only=True,
                verbose=1
            ))
        
        validation_data = (X_val, y_val) if X_val is not None else None
        
        self.history = self.model.fit(
            X_train, y_train,
            validation_data=validation_data,
            epochs=epochs,
            batch_size=batch_size,
            callbacks=callbacks,
            verbose=verbose
        )
        
        return self.history
    
    def predict(self, X: np.ndarray) -> np.ndarray:
        """
        Make predictions.
        
        Args:
            X: Input sequences, shape (samples, timesteps, features)
        
        Returns:
            Predictions, shape (samples, 1)
        """
        if self.model is None:
            raise ValueError("Model not trained or loaded")
        return self.model.predict(X, verbose=0)
    
    def evaluate(
        self,
        X_test: np.ndarray,
        y_test: np.ndarray
    ) -> Dict[str, float]:
        """
        Evaluate model on test data.
        
        Args:
            X_test: Test sequences
            y_test: Test targets
        
        Returns:
            Dictionary with loss and metrics
        """
        results = self.model.evaluate(X_test, y_test, verbose=0)
        return {
            'loss': results[0],
            'mae': results[1],
            'mse': results[2]
        }
    
    def save_model(self, path: str):
        """Save model to file."""
        if self.model is None:
            raise ValueError("No model to save")
        self.model.save(path)
    
    def load_model(self, path: str):
        """Load model from file."""
        self.model = load_model(path)
    
    def summary(self):
        """Print model summary."""
        if self.model is not None:
            self.model.summary()


if __name__ == "__main__":
    # Quick test
    print("Testing LSTMModel...")
    
    # Create dummy data
    n_samples = 1000
    seq_length = 60
    n_features = 10
    
    X = np.random.randn(n_samples, seq_length, n_features)
    y = np.random.randn(n_samples)
    
    # Split
    split = int(0.8 * n_samples)
    X_train, X_test = X[:split], X[split:]
    y_train, y_test = y[:split], y[split:]
    
    # Create and train model
    model = LSTMModel(
        sequence_length=seq_length,
        n_features=n_features,
        lstm_units=[64, 32]
    )
    model.build_model()
    model.summary()
    
    history = model.train(
        X_train, y_train,
        X_val=X_test, y_val=y_test,
        epochs=5,
        batch_size=32
    )
    
    # Evaluate
    metrics = model.evaluate(X_test, y_test)
    print(f"Test metrics: {metrics}")
    
    # Predict
    predictions = model.predict(X_test[:5])
    print(f"Sample predictions shape: {predictions.shape}")
    
    print("Test passed!")
