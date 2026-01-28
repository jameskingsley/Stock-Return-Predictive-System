import pandas as pd
import yfinance as yf

# CONFIGURATION
SYMBOL = "AAPL"  
START_DATE = "2015-01-01"
END_DATE = "2026-01-25"
DATA_PATH = "data/processed_stock_data.csv"


# FUNCTION TO DOWNLOAD STOCK DATA
def get_stock_data(symbol: str, start: str, end: str) -> pd.DataFrame:
    """
    Downloads historical stock data using yfinance (OHLC + Adjusted Close + Volume)
    Returns a cleaned DataFrame ready for technical indicators
    """
    df = yf.download(symbol, start=start, end=end, auto_adjust=False)

    if df.empty:
        raise ValueError(f"No data returned for {symbol}. Check the ticker or date range.")

    # Flatten columns if MultiIndex exists
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)

    # Renaming columns
    df = df.rename(columns={
        'Open': 'open',
        'High': 'high',
        'Low': 'low',
        'Close': 'close',
        'Adj Close': 'adj_close',
        'Volume': 'volume'
    })

    # Ensure 'adj_close' exists
    if 'adj_close' not in df.columns:
        df['adj_close'] = df['close']

    # Convert index to datetime and sort
    df.index = pd.to_datetime(df.index)
    df.sort_index(ascending=True, inplace=True)

    return df

# FUNCTION TO ADD TECHNICAL INDICATORS
def add_technical_indicators(df: pd.DataFrame) -> pd.DataFrame:
    """
    Adds technical indicators for machine learning:
    - SMA_20, SMA_50
    - Target for next-day adjusted close
    """
    df['SMA_20'] = df['adj_close'].rolling(window=20).mean()
    df['SMA_50'] = df['adj_close'].rolling(window=50).mean()
    df['target_next_close'] = df['adj_close'].shift(-1)

    # Drop rows with NaN values created by rolling windows/shifts
    df.dropna(inplace=True)
    return df

# MAIN EXECUTION
if __name__ == "__main__":
    try:
        # Step 1: Download raw stock data
        raw_data = get_stock_data(SYMBOL, START_DATE, END_DATE)

        # Step 2: Add technical indicators
        processed_data = add_technical_indicators(raw_data)

        # Step 3: Save processed data to CSV
        processed_data.to_csv(DATA_PATH)
        print(f"Data for {SYMBOL} saved successfully to {DATA_PATH}")
        print(f"Data contains {processed_data.shape[0]} rows and {processed_data.shape[1]} columns.")

    except Exception as e:
        print(f"Failed to fetch or process data: {e}")
