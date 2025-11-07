"""
Data Preprocessor
실시간 스트리밍 데이터 전처리 모듈

Features:
- 데이터 정규화 (Normalization)
- 결측치 처리
- 이상치 제거
- 시퀀스 데이터 생성
- 스트리밍 데이터 처리
"""

import pandas as pd
import numpy as np
from typing import Tuple, Optional, List
from sklearn.preprocessing import MinMaxScaler, StandardScaler, RobustScaler
from loguru import logger
import pickle


class DataPreprocessor:
    """
    데이터 전처리 클래스

    스트리밍 및 배치 데이터를 모델 학습/예측을 위해 전처리합니다.
    """

    def __init__(
        self,
        scaler_type: str = "minmax",
        sequence_length: int = 60,
        feature_columns: Optional[List[str]] = None
    ):
        """
        초기화

        Args:
            scaler_type: 스케일러 타입 (minmax, standard, robust)
            sequence_length: 시퀀스 길이 (LSTM 등에 사용)
            feature_columns: 사용할 특성 컬럼 리스트
        """
        self.sequence_length = sequence_length
        self.feature_columns = feature_columns or [
            'open', 'high', 'low', 'close', 'volume'
        ]

        # 스케일러 선택
        self.scaler_type = scaler_type
        self.scaler = self._create_scaler(scaler_type)

        # 스케일러 학습 여부
        self.is_fitted = False

        logger.info(
            f"DataPreprocessor initialized "
            f"(scaler={scaler_type}, seq_len={sequence_length})"
        )

    def _create_scaler(self, scaler_type: str):
        """
        스케일러 생성

        Args:
            scaler_type: 스케일러 타입

        Returns:
            스케일러 객체
        """
        scaler_map = {
            "minmax": MinMaxScaler(feature_range=(0, 1)),
            "standard": StandardScaler(),
            "robust": RobustScaler(),
        }

        if scaler_type not in scaler_map:
            logger.warning(f"Unknown scaler type: {scaler_type}, using MinMaxScaler")
            scaler_type = "minmax"

        return scaler_map[scaler_type]

    def handle_missing_values(
        self,
        df: pd.DataFrame,
        method: str = "ffill"
    ) -> pd.DataFrame:
        """
        결측치 처리

        Args:
            df: 입력 DataFrame
            method: 처리 방법 (ffill, bfill, interpolate, drop)

        Returns:
            결측치가 처리된 DataFrame
        """
        original_len = len(df)
        null_count = df.isnull().sum().sum()

        if null_count == 0:
            return df

        logger.debug(f"Handling {null_count} missing values with method: {method}")

        if method == "ffill":
            df = df.fillna(method='ffill')
        elif method == "bfill":
            df = df.fillna(method='bfill')
        elif method == "interpolate":
            df = df.interpolate(method='linear')
        elif method == "drop":
            df = df.dropna()
        else:
            logger.warning(f"Unknown method: {method}, using ffill")
            df = df.fillna(method='ffill')

        # 첫 번째 행이 NaN인 경우 bfill
        df = df.fillna(method='bfill')

        final_len = len(df)
        if final_len < original_len:
            logger.debug(f"Dropped {original_len - final_len} rows with missing values")

        return df

    def remove_outliers(
        self,
        df: pd.DataFrame,
        columns: Optional[List[str]] = None,
        method: str = "iqr",
        threshold: float = 3.0
    ) -> pd.DataFrame:
        """
        이상치 제거

        Args:
            df: 입력 DataFrame
            columns: 이상치를 제거할 컬럼 리스트
            method: 방법 (iqr, zscore)
            threshold: 임계값 (IQR의 경우 1.5, Z-score의 경우 3.0 권장)

        Returns:
            이상치가 제거된 DataFrame
        """
        if columns is None:
            columns = ['close', 'volume']

        original_len = len(df)

        if method == "iqr":
            # IQR 방법
            for col in columns:
                Q1 = df[col].quantile(0.25)
                Q3 = df[col].quantile(0.75)
                IQR = Q3 - Q1
                lower_bound = Q1 - threshold * IQR
                upper_bound = Q3 + threshold * IQR

                df = df[(df[col] >= lower_bound) & (df[col] <= upper_bound)]

        elif method == "zscore":
            # Z-score 방법
            for col in columns:
                z_scores = np.abs((df[col] - df[col].mean()) / df[col].std())
                df = df[z_scores < threshold]

        final_len = len(df)
        removed_count = original_len - final_len

        if removed_count > 0:
            logger.debug(f"Removed {removed_count} outliers using {method} method")

        return df

    def fit_scaler(self, df: pd.DataFrame) -> 'DataPreprocessor':
        """
        스케일러 학습

        Args:
            df: 학습용 DataFrame

        Returns:
            self (메서드 체이닝용)
        """
        if self.feature_columns:
            features = df[self.feature_columns].values
        else:
            features = df.values

        self.scaler.fit(features)
        self.is_fitted = True

        logger.info(f"Scaler fitted with {len(features)} samples")
        return self

    def transform(self, df: pd.DataFrame) -> np.ndarray:
        """
        데이터 정규화

        Args:
            df: 입력 DataFrame

        Returns:
            정규화된 numpy 배열
        """
        if not self.is_fitted:
            logger.warning("Scaler not fitted yet, fitting now...")
            self.fit_scaler(df)

        if self.feature_columns:
            features = df[self.feature_columns].values
        else:
            features = df.values

        scaled_data = self.scaler.transform(features)

        logger.debug(f"Transformed {len(scaled_data)} samples")
        return scaled_data

    def inverse_transform(self, data: np.ndarray) -> np.ndarray:
        """
        정규화 역변환

        Args:
            data: 정규화된 데이터

        Returns:
            원래 스케일로 복원된 데이터
        """
        if not self.is_fitted:
            raise ValueError("Scaler must be fitted before inverse transform")

        original_data = self.scaler.inverse_transform(data)

        logger.debug(f"Inverse transformed {len(original_data)} samples")
        return original_data

    def create_sequences(
        self,
        data: np.ndarray,
        target_column_idx: int = 3  # 'close' 컬럼 인덱스
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        시계열 시퀀스 데이터 생성 (LSTM 등에 사용)

        Args:
            data: 입력 데이터 (정규화된 상태)
            target_column_idx: 타겟 컬럼 인덱스 (기본값: 3 = close)

        Returns:
            (X, y) 튜플
            - X: (samples, sequence_length, features)
            - y: (samples,)
        """
        X, y = [], []

        for i in range(self.sequence_length, len(data)):
            X.append(data[i - self.sequence_length:i])
            y.append(data[i, target_column_idx])

        X = np.array(X)
        y = np.array(y)

        logger.info(
            f"Created sequences: X shape={X.shape}, y shape={y.shape}"
        )

        return X, y

    def process_realtime_data(
        self,
        df: pd.DataFrame,
        is_training: bool = False
    ) -> np.ndarray:
        """
        실시간 스트리밍 데이터 처리

        Args:
            df: 입력 DataFrame
            is_training: 학습 모드 여부 (True면 스케일러 학습)

        Returns:
            전처리된 numpy 배열
        """
        # 결측치 처리
        df = self.handle_missing_values(df)

        # 특성 선택
        if self.feature_columns:
            df = df[self.feature_columns]

        # 스케일러 학습 (학습 모드인 경우)
        if is_training:
            self.fit_scaler(df)

        # 정규화
        scaled_data = self.transform(df)

        logger.debug(f"Processed realtime data: {scaled_data.shape}")
        return scaled_data

    def save_scaler(self, filepath: str):
        """
        스케일러 저장

        Args:
            filepath: 저장 경로
        """
        if not self.is_fitted:
            logger.warning("Scaler is not fitted yet")

        with open(filepath, 'wb') as f:
            pickle.dump(self.scaler, f)

        logger.info(f"Scaler saved to {filepath}")

    def load_scaler(self, filepath: str):
        """
        스케일러 로드

        Args:
            filepath: 로드 경로
        """
        with open(filepath, 'rb') as f:
            self.scaler = pickle.load(f)

        self.is_fitted = True
        logger.info(f"Scaler loaded from {filepath}")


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

    print("=== Original Data ===")
    print(df.head())

    # 전처리기 생성
    preprocessor = DataPreprocessor(
        scaler_type="minmax",
        sequence_length=10
    )

    # 데이터 처리
    scaled_data = preprocessor.process_realtime_data(df, is_training=True)

    print("\n=== Scaled Data ===")
    print(scaled_data[:5])

    # 시퀀스 생성
    X, y = preprocessor.create_sequences(scaled_data)

    print("\n=== Sequences ===")
    print(f"X shape: {X.shape}")
    print(f"y shape: {y.shape}")
    print(f"Sample X[0]:\n{X[0]}")
    print(f"Sample y[0]: {y[0]}")
