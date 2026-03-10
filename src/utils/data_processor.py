"""
Data Processor
==============

Utilities for downloading, preprocessing, and preparing
cryptocurrency data for training.

Data Sources:
    - Binance API (primary)
    - Yahoo Finance (secondary)

Features Generated:
    - OHLCV (Open, High, Low, Close, Volume)
    - Technical Indicators (RSI, MACD, Bollinger Bands, etc.)
    - Normalized versions for neural network training

Author: [NgocBao]
Date: 2025
"""

import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler, StandardScaler
from typing import Tuple, Optional, List, Dict
import os
import warnings
warnings.filterwarnings('ignore')

try:
    import yfinance as yf
    YFINANCE_AVAILABLE = True
except ImportError:
    YFINANCE_AVAILABLE = False

try:
    from binance.client import Client
    BINANCE_AVAILABLE = True
except ImportError:
    BINANCE_AVAILABLE = False


class DataProcessor:
    """
    Cryptocurrency data processor for ML/RL training.
    
    Example:
        >>> processor = DataProcessor()
        >>> df = processor.download_data('BTC-USD', '2020-01-01', '2024-12-31')
        >>> df = processor.add_technical_indicators(df)
        >>> X_train, X_test, y_train, y_test = processor.prepare_sequences(df)
    """
    
    def __init__(
        self,
        sequence_length: int = 60,
        train_ratio: float = 0.8,
        feature_columns: Optional[List[str]] = None
    ):
        """
        Initialize data processor.
        
        Args:
            sequence_length: Lookback window for sequences
            train_ratio: Ratio of data for training
            feature_columns: Columns to use as features
        """
        self.sequence_length = sequence_length
        self.train_ratio = train_ratio
        self.feature_columns = feature_columns or [
            'open', 'high', 'low', 'close', 'volume',
            'rsi', 'macd', 'macd_signal', 'bb_upper', 'bb_lower'
        ]
        
        self.scaler_features = MinMaxScaler()
        self.scaler_target = MinMaxScaler()
        
    def download_data(
        self,
        symbol: str = 'BTC-USD',
        start_date: str = '2020-01-01',
        end_date: Optional[str] = None,
        interval: str = '1d',
        source: str = 'auto'
    ) -> pd.DataFrame:
        """
        Download historical price data.
        
        Args:
            symbol: Trading symbol (e.g., 'BTC-USD', 'BTCUSDT')
            start_date: Start date string
            end_date: End date string (default: today)
            interval: Data interval ('1d', '1h', etc.)
            source: 'yfinance', 'binance', or 'auto'
        
        Returns:
            DataFrame with OHLCV data
        """
        if source == 'auto':
            if YFINANCE_AVAILABLE:
                source = 'yfinance'
            elif BINANCE_AVAILABLE:
                source = 'binance'
            else:
                raise ImportError("No data source available. Install yfinance or python-binance")
        
        if source == 'yfinance':
            return self._download_yfinance(symbol, start_date, end_date, interval)
        elif source == 'binance':
            return self._download_binance(symbol, start_date, end_date, interval)
        else:
            raise ValueError(f"Unknown source: {source}")
    
    def _download_yfinance(
        self,
        symbol: str,
        start: str,
        end: Optional[str],
        interval: str
    ) -> pd.DataFrame:
        """Download from Yahoo Finance."""
        ticker = yf.Ticker(symbol)
        df = ticker.history(start=start, end=end, interval=interval)
        
        df.columns = df.columns.str.lower()
        df = df.reset_index()
        df.columns = [c.lower() for c in df.columns]
        
        # Standardize column names
        if 'date' in df.columns:
            df = df.rename(columns={'date': 'timestamp'})
        
        return df[['timestamp', 'open', 'high', 'low', 'close', 'volume']]
    
    def _download_binance(
        self,
        symbol: str,
        start: str,
        end: Optional[str],
        interval: str
    ) -> pd.DataFrame:
        """Download from Binance API."""
        client = Client()
        
        interval_map = {
            '1d': Client.KLINE_INTERVAL_1DAY,
            '1h': Client.KLINE_INTERVAL_1HOUR,
            '4h': Client.KLINE_INTERVAL_4HOUR
        }
        
        klines = client.get_historical_klines(
            symbol.replace('-', ''),
            interval_map.get(interval, Client.KLINE_INTERVAL_1DAY),
            start,
            end
        )
        
        df = pd.DataFrame(klines, columns=[
            'timestamp', 'open', 'high', 'low', 'close', 'volume',
            'close_time', 'quote_volume', 'trades', 'taker_buy_base',
            'taker_buy_quote', 'ignore'
        ])
        
        df['timestamp'] = pd.to_datetime(df['timestamp'], unit='ms')
        for col in ['open', 'high', 'low', 'close', 'volume']:
            df[col] = df[col].astype(float)
        
        return df[['timestamp', 'open', 'high', 'low', 'close', 'volume']]
    
    def add_technical_indicators(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Add technical indicators to dataframe.
        
        Indicators:
            - RSI (14-period)
            - MACD (12, 26, 9)
            - Bollinger Bands (20-period, 2 std)
            - SMA (20, 50)
            - EMA (12, 26)
            - ATR (14-period)
        """
        df = df.copy()
        
        # RSI
        delta = df['close'].diff()
        gain = delta.where(delta > 0, 0).rolling(window=14).mean()
        loss = (-delta.where(delta < 0, 0)).rolling(window=14).mean()
        rs = gain / loss.replace(0, 1e-10)
        df['rsi'] = 100 - (100 / (1 + rs))
        
        # MACD
        ema12 = df['close'].ewm(span=12, adjust=False).mean()
        ema26 = df['close'].ewm(span=26, adjust=False).mean()
        df['macd'] = ema12 - ema26
        df['macd_signal'] = df['macd'].ewm(span=9, adjust=False).mean()
        df['macd_hist'] = df['macd'] - df['macd_signal']
        
        # Bollinger Bands
        sma20 = df['close'].rolling(window=20).mean()
        std20 = df['close'].rolling(window=20).std()
        df['bb_upper'] = sma20 + (std20 * 2)
        df['bb_lower'] = sma20 - (std20 * 2)
        df['bb_middle'] = sma20
        
        # Moving Averages
        df['sma_20'] = df['close'].rolling(window=20).mean()
        df['sma_50'] = df['close'].rolling(window=50).mean()
        df['ema_12'] = ema12
        df['ema_26'] = ema26
        
        # ATR
        high_low = df['high'] - df['low']
        high_close = (df['high'] - df['close'].shift()).abs()
        low_close = (df['low'] - df['close'].shift()).abs()
        tr = pd.concat([high_low, high_close, low_close], axis=1).max(axis=1)
        df['atr'] = tr.rolling(window=14).mean()
        
        # Log returns
        df['log_return'] = np.log(df['close'] / df['close'].shift(1))
        
        # Volatility
        df['volatility'] = df['log_return'].rolling(window=20).std()
        
        # Fill NaN values
        df = df.fillna(method='bfill').fillna(method='ffill')
        
        return df
    
    def prepare_sequences(
        self,
        df: pd.DataFrame,
        target_column: str = 'close'
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """
        Prepare sequences for LSTM training.
        
        Args:
            df: DataFrame with features
            target_column: Column to predict
        
        Returns:
            (X_train, X_test, y_train, y_test)
        """
        # Get feature columns that exist
        available_features = [c for c in self.feature_columns if c in df.columns]
        
        # Scale features
        features = df[available_features].values
        scaled_features = self.scaler_features.fit_transform(features)
        
        # Scale target
        target = df[[target_column]].values
        scaled_target = self.scaler_target.fit_transform(target)
        
        # Create sequences
        X, y = [], []
        for i in range(self.sequence_length, len(scaled_features)):
            X.append(scaled_features[i-self.sequence_length:i])
            y.append(scaled_target[i])
        
        X = np.array(X)
        y = np.array(y)
        
        # Split
        split_idx = int(len(X) * self.train_ratio)
        X_train, X_test = X[:split_idx], X[split_idx:]
        y_train, y_test = y[:split_idx], y[split_idx:]
        
        return X_train, X_test, y_train, y_test
    
    def inverse_transform_price(self, scaled_prices: np.ndarray) -> np.ndarray:
        """Convert scaled prices back to original scale."""
        return self.scaler_target.inverse_transform(scaled_prices.reshape(-1, 1))
    
    def save_processed_data(
        self,
        df: pd.DataFrame,
        path: str,
        split: bool = True
    ):
        """
        Save processed data to CSV files.
        
        Args:
            df: Processed DataFrame
            path: Directory to save files
            split: If True, save train/val/test splits
        """
        os.makedirs(path, exist_ok=True)
        
        if split:
            train_idx = int(len(df) * 0.7)
            val_idx = int(len(df) * 0.85)
            
            df.iloc[:train_idx].to_csv(f"{path}/train.csv", index=False)
            df.iloc[train_idx:val_idx].to_csv(f"{path}/val.csv", index=False)
            df.iloc[val_idx:].to_csv(f"{path}/test.csv", index=False)
        else:
            df.to_csv(f"{path}/full_data.csv", index=False)
    
    @staticmethod
    def load_processed_data(path: str) -> pd.DataFrame:
        """Load processed data from CSV."""
        return pd.read_csv(path)


def calculate_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    """
    Calculate regression metrics.
    
    Args:
        y_true: Ground truth values
        y_pred: Predicted values
    
    Returns:
        Dict with MAE, MSE, RMSE, MAPE, R²
    """
    from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
    
    y_true = np.array(y_true).flatten()
    y_pred = np.array(y_pred).flatten()
    
    mae = mean_absolute_error(y_true, y_pred)
    mse = mean_squared_error(y_true, y_pred)
    rmse = np.sqrt(mse)
    mape = np.mean(np.abs((y_true - y_pred) / y_true)) * 100
    r2 = r2_score(y_true, y_pred)
    
    return {
        'MAE': mae,
        'MSE': mse,
        'RMSE': rmse,
        'MAPE': mape,
        'R2': r2
    }


if __name__ == "__main__":
    print("Testing DataProcessor...")
    
    # Create sample data
    dates = pd.date_range('2023-01-01', periods=365, freq='D')
    prices = 30000 + np.cumsum(np.random.randn(365) * 500)
    
    df = pd.DataFrame({
        'timestamp': dates,
        'open': prices * 0.99,
        'high': prices * 1.02,
        'low': prices * 0.98,
        'close': prices,
        'volume': np.random.randint(1000, 10000, 365)
    })
    
    # Process data
    processor = DataProcessor(sequence_length=30)
    df = processor.add_technical_indicators(df)
    
    print(f"Data shape: {df.shape}")
    print(f"Columns: {df.columns.tolist()}")
    
    # Prepare sequences
    X_train, X_test, y_train, y_test = processor.prepare_sequences(df)
    print(f"X_train shape: {X_train.shape}")
    print(f"y_train shape: {y_train.shape}")
    
    print("Test passed!")
