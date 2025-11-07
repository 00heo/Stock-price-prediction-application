"""
Feature Engineering Module
주가 예측을 위한 피처 생성 모듈

Features:
- 기술적 지표 (RSI, MACD, Bollinger Bands 등)
- 이동평균 (SMA, EMA)
- 가격 변화율
- 거래량 지표
- 시간 기반 피처
"""

import pandas as pd
import numpy as np
from typing import List, Optional
from loguru import logger
import ta


class FeatureEngineer:
    """
    피처 엔지니어링 클래스

    다양한 기술적 지표와 파생 변수를 생성합니다.
    """

    def __init__(self):
        """초기화"""
        logger.info("FeatureEngineer initialized")

    def add_price_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        가격 기반 피처 추가

        Args:
            df: 입력 DataFrame (open, high, low, close 컬럼 필요)

        Returns:
            피처가 추가된 DataFrame
        """
        df = df.copy()

        # 가격 변화
        df['price_change'] = df['close'].pct_change()
        df['price_change_abs'] = df['close'].diff()

        # 고가-저가 범위
        df['high_low_range'] = df['high'] - df['low']
        df['high_low_pct'] = (df['high'] - df['low']) / df['low']

        # 시가-종가 차이
        df['open_close_diff'] = df['close'] - df['open']
        df['open_close_pct'] = (df['close'] - df['open']) / df['open']

        # 로그 수익률
        df['log_return'] = np.log(df['close'] / df['close'].shift(1))

        # 누적 수익률
        df['cumulative_return'] = (1 + df['price_change']).cumprod() - 1

        logger.debug("Added price-based features")
        return df

    def add_moving_averages(
        self,
        df: pd.DataFrame,
        windows: List[int] = [5, 10, 20, 50, 200]
    ) -> pd.DataFrame:
        """
        이동평균 피처 추가

        Args:
            df: 입력 DataFrame
            windows: 이동평균 윈도우 크기 리스트

        Returns:
            이동평균이 추가된 DataFrame
        """
        df = df.copy()

        for window in windows:
            # 단순 이동평균 (SMA)
            df[f'sma_{window}'] = df['close'].rolling(window=window).mean()

            # 지수 이동평균 (EMA)
            df[f'ema_{window}'] = df['close'].ewm(span=window, adjust=False).mean()

            # 이동평균과의 차이
            df[f'close_sma_{window}_diff'] = df['close'] - df[f'sma_{window}']
            df[f'close_ema_{window}_diff'] = df['close'] - df[f'ema_{window}']

        logger.debug(f"Added moving averages for windows: {windows}")
        return df

    def add_volume_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        거래량 기반 피처 추가

        Args:
            df: 입력 DataFrame (volume 컬럼 필요)

        Returns:
            거래량 피처가 추가된 DataFrame
        """
        df = df.copy()

        # 거래량 변화율
        df['volume_change'] = df['volume'].pct_change()

        # 거래량 이동평균
        df['volume_ma_5'] = df['volume'].rolling(window=5).mean()
        df['volume_ma_20'] = df['volume'].rolling(window=20).mean()

        # 거래량 비율
        df['volume_ratio_5'] = df['volume'] / df['volume_ma_5']
        df['volume_ratio_20'] = df['volume'] / df['volume_ma_20']

        # 가격-거래량 곱
        df['price_volume'] = df['close'] * df['volume']

        logger.debug("Added volume-based features")
        return df

    def add_technical_indicators(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        기술적 지표 추가 (ta 라이브러리 사용)

        Args:
            df: 입력 DataFrame

        Returns:
            기술적 지표가 추가된 DataFrame
        """
        df = df.copy()

        # RSI (Relative Strength Index)
        df['rsi_14'] = ta.momentum.RSIIndicator(
            close=df['close'],
            window=14
        ).rsi()

        # MACD (Moving Average Convergence Divergence)
        macd = ta.trend.MACD(close=df['close'])
        df['macd'] = macd.macd()
        df['macd_signal'] = macd.macd_signal()
        df['macd_diff'] = macd.macd_diff()

        # Bollinger Bands
        bollinger = ta.volatility.BollingerBands(
            close=df['close'],
            window=20,
            window_dev=2
        )
        df['bb_upper'] = bollinger.bollinger_hband()
        df['bb_middle'] = bollinger.bollinger_mavg()
        df['bb_lower'] = bollinger.bollinger_lband()
        df['bb_width'] = df['bb_upper'] - df['bb_lower']
        df['bb_position'] = (df['close'] - df['bb_lower']) / df['bb_width']

        # Stochastic Oscillator
        stoch = ta.momentum.StochasticOscillator(
            high=df['high'],
            low=df['low'],
            close=df['close'],
            window=14,
            smooth_window=3
        )
        df['stoch_k'] = stoch.stoch()
        df['stoch_d'] = stoch.stoch_signal()

        # ADX (Average Directional Index)
        df['adx'] = ta.trend.ADXIndicator(
            high=df['high'],
            low=df['low'],
            close=df['close'],
            window=14
        ).adx()

        # CCI (Commodity Channel Index)
        df['cci'] = ta.trend.CCIIndicator(
            high=df['high'],
            low=df['low'],
            close=df['close'],
            window=20
        ).cci()

        # ATR (Average True Range)
        df['atr'] = ta.volatility.AverageTrueRange(
            high=df['high'],
            low=df['low'],
            close=df['close'],
            window=14
        ).average_true_range()

        # OBV (On-Balance Volume)
        df['obv'] = ta.volume.OnBalanceVolumeIndicator(
            close=df['close'],
            volume=df['volume']
        ).on_balance_volume()

        logger.debug("Added technical indicators")
        return df

    def add_momentum_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        모멘텀 피처 추가

        Args:
            df: 입력 DataFrame

        Returns:
            모멘텀 피처가 추가된 DataFrame
        """
        df = df.copy()

        # ROC (Rate of Change)
        for period in [5, 10, 20]:
            df[f'roc_{period}'] = df['close'].pct_change(periods=period)

        # 모멘텀
        for period in [5, 10, 20]:
            df[f'momentum_{period}'] = df['close'] - df['close'].shift(period)

        logger.debug("Added momentum features")
        return df

    def add_time_features(self, df: pd.DataFrame, timestamp_col: str = 'timestamp') -> pd.DataFrame:
        """
        시간 기반 피처 추가

        Args:
            df: 입력 DataFrame
            timestamp_col: 타임스탬프 컬럼명

        Returns:
            시간 피처가 추가된 DataFrame
        """
        df = df.copy()

        if timestamp_col not in df.columns:
            logger.warning(f"Timestamp column '{timestamp_col}' not found")
            return df

        # 타임스탬프를 datetime으로 변환
        if not pd.api.types.is_datetime64_any_dtype(df[timestamp_col]):
            df[timestamp_col] = pd.to_datetime(df[timestamp_col])

        # 시간 정보 추출
        df['year'] = df[timestamp_col].dt.year
        df['month'] = df[timestamp_col].dt.month
        df['day'] = df[timestamp_col].dt.day
        df['dayofweek'] = df[timestamp_col].dt.dayofweek
        df['quarter'] = df[timestamp_col].dt.quarter
        df['is_month_start'] = df[timestamp_col].dt.is_month_start.astype(int)
        df['is_month_end'] = df[timestamp_col].dt.is_month_end.astype(int)

        # 순환 인코딩 (월, 요일)
        df['month_sin'] = np.sin(2 * np.pi * df['month'] / 12)
        df['month_cos'] = np.cos(2 * np.pi * df['month'] / 12)
        df['dayofweek_sin'] = np.sin(2 * np.pi * df['dayofweek'] / 7)
        df['dayofweek_cos'] = np.cos(2 * np.pi * df['dayofweek'] / 7)

        logger.debug("Added time-based features")
        return df

    def add_all_features(
        self,
        df: pd.DataFrame,
        timestamp_col: str = 'timestamp'
    ) -> pd.DataFrame:
        """
        모든 피처 추가

        Args:
            df: 입력 DataFrame
            timestamp_col: 타임스탬프 컬럼명

        Returns:
            모든 피처가 추가된 DataFrame
        """
        df = df.copy()

        # 가격 피처
        df = self.add_price_features(df)

        # 이동평균
        df = self.add_moving_averages(df)

        # 거래량 피처
        if 'volume' in df.columns:
            df = self.add_volume_features(df)

        # 기술적 지표
        df = self.add_technical_indicators(df)

        # 모멘텀 피처
        df = self.add_momentum_features(df)

        # 시간 피처
        if timestamp_col in df.columns:
            df = self.add_time_features(df, timestamp_col)

        # NaN 제거 (초기 행들)
        initial_len = len(df)
        df = df.dropna()
        final_len = len(df)

        logger.info(
            f"Added all features. Rows: {initial_len} -> {final_len} "
            f"(dropped {initial_len - final_len} rows with NaN)"
        )

        return df

    def select_features(
        self,
        df: pd.DataFrame,
        feature_list: Optional[List[str]] = None
    ) -> pd.DataFrame:
        """
        특정 피처만 선택

        Args:
            df: 입력 DataFrame
            feature_list: 선택할 피처 리스트 (None이면 모든 피처)

        Returns:
            선택된 피처만 포함된 DataFrame
        """
        if feature_list is None:
            return df

        available_features = [col for col in feature_list if col in df.columns]
        missing_features = set(feature_list) - set(available_features)

        if missing_features:
            logger.warning(f"Missing features: {missing_features}")

        selected_df = df[available_features]

        logger.debug(f"Selected {len(available_features)} features")
        return selected_df


# 사용 예시
if __name__ == "__main__":
    """테스트 코드"""
    # 샘플 데이터 생성
    np.random.seed(42)
    dates = pd.date_range('2023-01-01', periods=100, freq='D')
    df = pd.DataFrame({
        'timestamp': dates,
        'open': np.random.uniform(100, 200, 100),
        'high': np.random.uniform(100, 200, 100),
        'low': np.random.uniform(100, 200, 100),
        'close': np.random.uniform(100, 200, 100),
        'volume': np.random.randint(1000000, 10000000, 100)
    })

    # 종가가 논리적으로 유효하도록 조정
    df['high'] = df[['open', 'high', 'close']].max(axis=1)
    df['low'] = df[['open', 'low', 'close']].min(axis=1)

    print("=== Original Data ===")
    print(df.head())
    print(f"Columns: {df.columns.tolist()}")

    # 피처 엔지니어링
    engineer = FeatureEngineer()
    df_engineered = engineer.add_all_features(df)

    print("\n=== Engineered Data ===")
    print(df_engineered.head())
    print(f"\nTotal columns: {len(df_engineered.columns)}")
    print(f"Columns: {df_engineered.columns.tolist()}")

    # 특정 피처 선택
    selected_features = [
        'close', 'volume', 'rsi_14', 'macd', 'sma_20', 'ema_20'
    ]
    df_selected = engineer.select_features(df_engineered, selected_features)

    print("\n=== Selected Features ===")
    print(df_selected.head())
