"""
Data Download Script
=====================

Download and preprocess Bitcoin price data.

Sources:
    - Yahoo Finance (yfinance)
    - Binance API

Usage:
    # Download from Yahoo Finance
    python scripts/download_data.py --source yahoo --symbol BTC-USD
    
    # Download from Binance
    python scripts/download_data.py --source binance --symbol BTCUSDT
    
    # Custom date range
    python scripts/download_data.py --start 2020-01-01 --end 2024-01-01

Author: [Your Name]
Date: 2025
"""

import argparse
import os
from datetime import datetime, timedelta
from pathlib import Path
import pandas as pd
import numpy as np


def download_from_yahoo(
    symbol: str = 'BTC-USD',
    start_date: str = None,
    end_date: str = None,
    interval: str = '1h'
) -> pd.DataFrame:
    """
    Download data from Yahoo Finance.
    
    Args:
        symbol: Trading pair (e.g., 'BTC-USD')
        start_date: Start date (YYYY-MM-DD)
        end_date: End date (YYYY-MM-DD)
        interval: Data interval ('1h', '1d')
    
    Returns:
        DataFrame with OHLCV data
    """
    try:
        import yfinance as yf
    except ImportError:
        raise ImportError("Please install yfinance: pip install yfinance")
    
    if end_date is None:
        end_date = datetime.now().strftime('%Y-%m-%d')
    if start_date is None:
        start_date = (datetime.now() - timedelta(days=729)).strftime('%Y-%m-%d')
    
    # Yahoo Finance limits 1h data to the last 730 days.
    # If the requested range exceeds that, download in chunks.
    start_dt = datetime.strptime(start_date, '%Y-%m-%d')
    end_dt = datetime.strptime(end_date, '%Y-%m-%d')
    max_span = timedelta(days=729)  # stay safely within 730-day limit
    
    print(f"Downloading {symbol} from Yahoo Finance...")
    print(f"Period: {start_date} to {end_date}")
    print(f"Interval: {interval}")
    
    ticker = yf.Ticker(symbol)
    
    intraday_intervals = ('1m', '2m', '5m', '15m', '30m', '60m', '90m', '1h')
    
    if interval in intraday_intervals and (end_dt - start_dt) > max_span:
        # Download in chunks for intraday data
        chunks = []
        chunk_start = start_dt
        while chunk_start < end_dt:
            chunk_end = min(chunk_start + max_span, end_dt)
            print(f"  Chunk: {chunk_start.date()} -> {chunk_end.date()}")
            try:
                chunk = ticker.history(
                    start=chunk_start.strftime('%Y-%m-%d'),
                    end=chunk_end.strftime('%Y-%m-%d'),
                    interval=interval
                )
                if not chunk.empty:
                    chunks.append(chunk)
            except Exception as e:
                print(f"  Warning: chunk failed ({e})")
            chunk_start = chunk_end
        
        if chunks:
            df = pd.concat(chunks)
            df = df[~df.index.duplicated(keep='first')].sort_index()
        else:
            df = pd.DataFrame()
    else:
        try:
            df = ticker.history(start=start_date, end=end_date, interval=interval)
        except Exception:
            df = pd.DataFrame()
    
    # Fallback: if intraday data unavailable, retry with daily interval
    if df.empty and interval in intraday_intervals:
        print(f"\nWarning: {interval} data unavailable for {symbol}.")
        print("Falling back to daily (1d) interval...")
        df = ticker.history(start=start_date, end=end_date, interval='1d')

    if df.empty:
        raise ValueError(f"No data returned for {symbol}")
    
    # Rename columns to lowercase
    df.columns = [c.lower() for c in df.columns]
    
    # Add timestamp column
    df['timestamp'] = df.index.astype(int) // 10**9
    df['date'] = df.index
    
    # Select required columns
    columns = ['date', 'timestamp', 'open', 'high', 'low', 'close', 'volume']
    df = df[[c for c in columns if c in df.columns]]
    
    df.reset_index(drop=True, inplace=True)
    
    print(f"Downloaded {len(df)} records")
    
    return df


def download_from_binance(
    symbol: str = 'BTCUSDT',
    start_date: str = None,
    end_date: str = None,
    interval: str = '1h'
) -> pd.DataFrame:
    """
    Download data from Binance API.
    
    Args:
        symbol: Trading pair (e.g., 'BTCUSDT')
        start_date: Start date (YYYY-MM-DD)
        end_date: End date (YYYY-MM-DD)
        interval: Kline interval ('1h', '4h', '1d')
    
    Returns:
        DataFrame with OHLCV data
    """
    try:
        import requests
    except ImportError:
        raise ImportError("Please install requests: pip install requests")
    
    if start_date is None:
        start_date = (datetime.now() - timedelta(days=730)).strftime('%Y-%m-%d')
    if end_date is None:
        end_date = datetime.now().strftime('%Y-%m-%d')
    
    print(f"Downloading {symbol} from Binance...")
    print(f"Period: {start_date} to {end_date}")
    print(f"Interval: {interval}")
    
    # Convert dates to timestamps
    start_ts = int(datetime.strptime(start_date, '%Y-%m-%d').timestamp() * 1000)
    end_ts = int(datetime.strptime(end_date, '%Y-%m-%d').timestamp() * 1000)
    
    url = 'https://api.binance.com/api/v3/klines'
    
    all_data = []
    current_ts = start_ts
    
    while current_ts < end_ts:
        params = {
            'symbol': symbol,
            'interval': interval,
            'startTime': current_ts,
            'endTime': end_ts,
            'limit': 1000
        }
        
        response = requests.get(url, params=params)
        data = response.json()
        
        if not data:
            break
        
        all_data.extend(data)
        current_ts = data[-1][0] + 1
        
        print(f"  Downloaded {len(all_data)} records...", end='\r')
    
    print(f"\nTotal records: {len(all_data)}")
    
    # Convert to DataFrame
    df = pd.DataFrame(all_data, columns=[
        'timestamp', 'open', 'high', 'low', 'close', 'volume',
        'close_time', 'quote_volume', 'trades', 'taker_buy_base',
        'taker_buy_quote', 'ignore'
    ])
    
    # Convert types
    df['timestamp'] = pd.to_datetime(df['timestamp'], unit='ms')
    df['date'] = df['timestamp']
    df[['open', 'high', 'low', 'close', 'volume']] = \
        df[['open', 'high', 'low', 'close', 'volume']].astype(float)
    
    # Select columns
    df = df[['date', 'timestamp', 'open', 'high', 'low', 'close', 'volume']]
    
    return df


def add_technical_indicators(df: pd.DataFrame) -> pd.DataFrame:
    """
    Add technical indicators to the dataframe.
    
    Indicators:
        - SMA (7, 25, 99)
        - EMA (12, 26)
        - RSI (14)
        - MACD
        - Bollinger Bands
        - ATR
    """
    df = df.copy()
    
    # Simple Moving Averages
    for period in [7, 25, 99]:
        df[f'sma_{period}'] = df['close'].rolling(window=period).mean()
    
    # Exponential Moving Averages
    df['ema_12'] = df['close'].ewm(span=12).mean()
    df['ema_26'] = df['close'].ewm(span=26).mean()
    
    # MACD
    df['macd'] = df['ema_12'] - df['ema_26']
    df['macd_signal'] = df['macd'].ewm(span=9).mean()
    df['macd_hist'] = df['macd'] - df['macd_signal']
    
    # RSI
    delta = df['close'].diff()
    gain = delta.where(delta > 0, 0).rolling(window=14).mean()
    loss = (-delta.where(delta < 0, 0)).rolling(window=14).mean()
    rs = gain / (loss + 1e-10)
    df['rsi'] = 100 - (100 / (1 + rs))
    
    # Bollinger Bands
    df['bb_middle'] = df['close'].rolling(window=20).mean()
    bb_std = df['close'].rolling(window=20).std()
    df['bb_upper'] = df['bb_middle'] + 2 * bb_std
    df['bb_lower'] = df['bb_middle'] - 2 * bb_std
    df['bb_width'] = (df['bb_upper'] - df['bb_lower']) / df['bb_middle']
    
    # ATR (Average True Range)
    high_low = df['high'] - df['low']
    high_close = abs(df['high'] - df['close'].shift())
    low_close = abs(df['low'] - df['close'].shift())
    tr = pd.concat([high_low, high_close, low_close], axis=1).max(axis=1)
    df['atr'] = tr.rolling(window=14).mean()
    
    # Volume indicators
    df['volume_sma'] = df['volume'].rolling(window=20).mean()
    df['volume_ratio'] = df['volume'] / (df['volume_sma'] + 1e-10)
    
    # Returns
    df['returns'] = df['close'].pct_change()
    df['log_returns'] = np.log(df['close'] / df['close'].shift())
    
    # Volatility
    df['volatility'] = df['returns'].rolling(window=20).std() * np.sqrt(252)
    
    return df


def split_data(
    df: pd.DataFrame,
    train_ratio: float = 0.7,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15
) -> tuple:
    """
    Split data into train/validation/test sets.
    
    Args:
        df: Input DataFrame
        train_ratio: Training set ratio
        val_ratio: Validation set ratio
        test_ratio: Test set ratio
    
    Returns:
        Tuple of (train_df, val_df, test_df)
    """
    n = len(df)
    train_end = int(n * train_ratio)
    val_end = int(n * (train_ratio + val_ratio))
    
    train_df = df[:train_end].copy()
    val_df = df[train_end:val_end].copy()
    test_df = df[val_end:].copy()
    
    return train_df, val_df, test_df


def main():
    parser = argparse.ArgumentParser(description='Download Bitcoin Data')
    parser.add_argument('--source', type=str, default='yahoo',
                        choices=['yahoo', 'binance'],
                        help='Data source')
    parser.add_argument('--symbol', type=str, default='BTC-USD',
                        help='Trading symbol')
    parser.add_argument('--start', type=str, default=None,
                        help='Start date (YYYY-MM-DD)')
    parser.add_argument('--end', type=str, default=None,
                        help='End date (YYYY-MM-DD)')
    parser.add_argument('--interval', type=str, default='1h',
                        help='Data interval')
    parser.add_argument('--output', type=str, default='data',
                        help='Output directory')
    parser.add_argument('--no-indicators', action='store_true',
                        help='Skip adding technical indicators')
    parser.add_argument('--no-split', action='store_true',
                        help='Skip splitting into train/val/test')
    
    args = parser.parse_args()
    
    # Create directories
    raw_dir = os.path.join(args.output, 'raw')
    processed_dir = os.path.join(args.output, 'processed')
    os.makedirs(raw_dir, exist_ok=True)
    os.makedirs(processed_dir, exist_ok=True)
    
    # Download data
    if args.source == 'yahoo':
        df = download_from_yahoo(
            symbol=args.symbol,
            start_date=args.start,
            end_date=args.end,
            interval=args.interval
        )
    else:
        df = download_from_binance(
            symbol=args.symbol,
            start_date=args.start,
            end_date=args.end,
            interval=args.interval
        )
    
    # Save raw data
    raw_path = os.path.join(raw_dir, f'{args.symbol.lower().replace("-", "")}.csv')
    df.to_csv(raw_path, index=False)
    print(f"\nRaw data saved to {raw_path}")
    
    # Add indicators
    if not args.no_indicators:
        print("\nAdding technical indicators...")
        df = add_technical_indicators(df)
        
        # Drop NaN rows
        original_len = len(df)
        df.dropna(inplace=True)
        print(f"Dropped {original_len - len(df)} rows with NaN values")
    
    # Split data
    if not args.no_split:
        print("\nSplitting data into train/val/test...")
        train_df, val_df, test_df = split_data(df)
        
        train_path = os.path.join(processed_dir, 'train.csv')
        val_path = os.path.join(processed_dir, 'val.csv')
        test_path = os.path.join(processed_dir, 'test.csv')
        
        train_df.to_csv(train_path, index=False)
        val_df.to_csv(val_path, index=False)
        test_df.to_csv(test_path, index=False)
        
        print(f"Train data: {len(train_df)} records -> {train_path}")
        print(f"Val data:   {len(val_df)} records -> {val_path}")
        print(f"Test data:  {len(test_df)} records -> {test_path}")
    else:
        # Save full processed data
        full_path = os.path.join(processed_dir, 'full.csv')
        df.to_csv(full_path, index=False)
        print(f"Full data saved to {full_path}")
    
    print("\n✅ Data download complete!")
    print(f"\nNext steps:")
    print(f"  1. Review data in {processed_dir}/")
    print(f"  2. Train model: python train_curriculum.py")


if __name__ == "__main__":
    main()
