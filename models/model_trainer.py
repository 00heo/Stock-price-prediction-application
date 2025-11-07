"""
Model Trainer
모델 학습 및 업데이트 관리 모듈

Features:
- 모델 자동 학습
- 주기적 모델 업데이트
- 모델 성능 모니터링
- 모델 버전 관리
"""

import numpy as np
import pandas as pd
from typing import Dict, Optional, Tuple
from datetime import datetime
from loguru import logger
import os
import json

from .lstm_model import LSTMPredictor
from .transformer_model import TransformerPredictor
from data_processing import DataPreprocessor, FeatureEngineer


class ModelTrainer:
    """
    모델 학습 및 관리 클래스

    LSTM과 Transformer 모델을 학습하고 주기적으로 업데이트합니다.
    """

    def __init__(
        self,
        model_type: str = "lstm",
        sequence_length: int = 60,
        model_save_dir: str = "./saved_models"
    ):
        """
        초기화

        Args:
            model_type: 모델 타입 ("lstm" or "transformer")
            sequence_length: 시퀀스 길이
            model_save_dir: 모델 저장 디렉토리
        """
        self.model_type = model_type.lower()
        self.sequence_length = sequence_length
        self.model_save_dir = model_save_dir

        # 디렉토리 생성
        os.makedirs(model_save_dir, exist_ok=True)

        # 전처리기 및 피처 엔지니어
        self.preprocessor = DataPreprocessor(sequence_length=sequence_length)
        self.feature_engineer = FeatureEngineer()

        # 모델
        self.model = None

        # 학습 히스토리
        self.training_history = []

        logger.info(
            f"ModelTrainer initialized "
            f"(type={model_type}, seq_len={sequence_length})"
        )

    def prepare_data(
        self,
        df: pd.DataFrame,
        add_features: bool = True,
        train_ratio: float = 0.7,
        val_ratio: float = 0.15
    ) -> Tuple:
        """
        데이터 준비 (전처리 및 분할)

        Args:
            df: 원본 DataFrame
            add_features: 피처 엔지니어링 수행 여부
            train_ratio: 학습 데이터 비율
            val_ratio: 검증 데이터 비율

        Returns:
            (X_train, y_train, X_val, y_val, X_test, y_test)
        """
        logger.info(f"Preparing data: {len(df)} samples")

        # 피처 엔지니어링
        if add_features:
            df = self.feature_engineer.add_all_features(df)
            logger.info(f"Features added: {len(df.columns)} columns")

        # 결측치 처리
        df = self.preprocessor.handle_missing_values(df)

        # 스케일링
        scaled_data = self.preprocessor.process_realtime_data(df, is_training=True)

        # 시퀀스 생성
        X, y = self.preprocessor.create_sequences(scaled_data)

        # 데이터 분할
        n_samples = len(X)
        train_size = int(n_samples * train_ratio)
        val_size = int(n_samples * val_ratio)

        X_train = X[:train_size]
        y_train = y[:train_size]
        X_val = X[train_size:train_size + val_size]
        y_val = y[train_size:train_size + val_size]
        X_test = X[train_size + val_size:]
        y_test = y[train_size + val_size:]

        logger.info(
            f"Data split: Train={len(X_train)}, "
            f"Val={len(X_val)}, Test={len(X_test)}"
        )

        return X_train, y_train, X_val, y_val, X_test, y_test

    def train_model(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_val: Optional[np.ndarray] = None,
        y_val: Optional[np.ndarray] = None,
        epochs: int = 50,
        batch_size: int = 32
    ) -> Dict:
        """
        모델 학습

        Args:
            X_train: 학습 데이터
            y_train: 학습 타겟
            X_val: 검증 데이터
            y_val: 검증 타겟
            epochs: 에포크 수
            batch_size: 배치 크기

        Returns:
            학습 히스토리
        """
        n_features = X_train.shape[2]

        # 모델 생성
        if self.model_type == "lstm":
            self.model = LSTMPredictor(
                sequence_length=self.sequence_length,
                n_features=n_features
            )
        elif self.model_type == "transformer":
            self.model = TransformerPredictor(
                n_features=n_features
            )
        else:
            raise ValueError(f"Unknown model type: {self.model_type}")

        logger.info(f"Training {self.model_type.upper()} model...")

        # 학습
        history = self.model.train(
            X_train, y_train,
            X_val, y_val,
            epochs=epochs,
            batch_size=batch_size
        )

        # 히스토리 저장
        self.training_history.append({
            'timestamp': datetime.now().isoformat(),
            'model_type': self.model_type,
            'epochs': epochs,
            'batch_size': batch_size,
            'history': history
        })

        return history

    def evaluate_model(
        self,
        X_test: np.ndarray,
        y_test: np.ndarray
    ) -> Dict:
        """
        모델 평가

        Args:
            X_test: 테스트 데이터
            y_test: 테스트 타겟

        Returns:
            평가 메트릭
        """
        if self.model is None:
            raise ValueError("Model not trained yet")

        metrics = self.model.evaluate(X_test, y_test)
        return metrics

    def save_model(self, version: Optional[str] = None):
        """
        모델 저장

        Args:
            version: 버전 문자열 (None이면 타임스탬프 사용)
        """
        if self.model is None:
            raise ValueError("No model to save")

        if version is None:
            version = datetime.now().strftime("%Y%m%d_%H%M%S")

        model_path = os.path.join(
            self.model_save_dir,
            f"{self.model_type}_model_{version}.h5"
        )

        self.model.save_model(model_path)

        # 전처리기 저장
        scaler_path = os.path.join(
            self.model_save_dir,
            f"scaler_{version}.pkl"
        )
        self.preprocessor.save_scaler(scaler_path)

        # 메타데이터 저장
        metadata = {
            'model_type': self.model_type,
            'version': version,
            'timestamp': datetime.now().isoformat(),
            'sequence_length': self.sequence_length,
            'training_history': self.training_history[-1] if self.training_history else None
        }

        metadata_path = os.path.join(
            self.model_save_dir,
            f"metadata_{version}.json"
        )

        with open(metadata_path, 'w') as f:
            json.dump(metadata, f, indent=2)

        logger.info(f"Model saved: version={version}")

    def load_model(self, version: str):
        """
        모델 로드

        Args:
            version: 버전 문자열
        """
        model_path = os.path.join(
            self.model_save_dir,
            f"{self.model_type}_model_{version}.h5"
        )

        # 모델 생성 후 로드
        if self.model_type == "lstm":
            self.model = LSTMPredictor(sequence_length=self.sequence_length)
            self.model.load_model(model_path)
        elif self.model_type == "transformer":
            self.model = TransformerPredictor()
            self.model.load_model(model_path)

        # 전처리기 로드
        scaler_path = os.path.join(
            self.model_save_dir,
            f"scaler_{version}.pkl"
        )
        self.preprocessor.load_scaler(scaler_path)

        logger.info(f"Model loaded: version={version}")

    def predict(self, X: np.ndarray) -> np.ndarray:
        """
        예측 수행

        Args:
            X: 입력 데이터

        Returns:
            예측값
        """
        if self.model is None:
            raise ValueError("Model not loaded or trained")

        return self.model.predict(X)


# 사용 예시
if __name__ == "__main__":
    """테스트 코드"""
    # 샘플 데이터 생성
    np.random.seed(42)
    dates = pd.date_range('2023-01-01', periods=500, freq='D')
    df = pd.DataFrame({
        'timestamp': dates,
        'open': np.random.uniform(100, 200, 500),
        'high': np.random.uniform(100, 200, 500),
        'low': np.random.uniform(100, 200, 500),
        'close': np.random.uniform(100, 200, 500),
        'volume': np.random.randint(1000000, 10000000, 500)
    })

    print("=== Model Trainer Test ===")
    print(f"Data shape: {df.shape}")

    # LSTM 학습
    print("\n=== Training LSTM ===")
    trainer_lstm = ModelTrainer(model_type="lstm", sequence_length=30)

    X_train, y_train, X_val, y_val, X_test, y_test = trainer_lstm.prepare_data(
        df,
        add_features=False  # 테스트 속도를 위해 피처 엔지니어링 생략
    )

    history = trainer_lstm.train_model(
        X_train, y_train,
        X_val, y_val,
        epochs=10,
        batch_size=32
    )

    metrics = trainer_lstm.evaluate_model(X_test, y_test)
    print(f"LSTM Metrics: {metrics}")

    # 모델 저장
    trainer_lstm.save_model(version="test_v1")

    print("\n=== Test Completed ===")
