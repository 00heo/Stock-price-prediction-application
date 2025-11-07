"""
LSTM Model
LSTM 기반 주가 예측 모델

Features:
- 단기/중기 예측
- 다층 LSTM 구조
- Dropout을 통한 과적합 방지
- 배치 정규화
"""

import numpy as np
from tensorflow.keras.models import Sequential, load_model
from tensorflow.keras.layers import LSTM, Dense, Dropout, BatchNormalization
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau, ModelCheckpoint
from typing import Tuple, Optional
from loguru import logger
import os


class LSTMPredictor:
    """
    LSTM 예측 모델 클래스

    시계열 주가 데이터를 학습하여 미래 가격을 예측합니다.
    """

    def __init__(
        self,
        sequence_length: int = 60,
        n_features: int = 5,
        lstm_units: list = [128, 64, 32],
        dropout_rate: float = 0.2,
        learning_rate: float = 0.001
    ):
        """
        초기화

        Args:
            sequence_length: 입력 시퀀스 길이
            n_features: 특성 수
            lstm_units: 각 LSTM 레이어의 유닛 수 리스트
            dropout_rate: 드롭아웃 비율
            learning_rate: 학습률
        """
        self.sequence_length = sequence_length
        self.n_features = n_features
        self.lstm_units = lstm_units
        self.dropout_rate = dropout_rate
        self.learning_rate = learning_rate

        self.model = None
        self.history = None

        logger.info(
            f"LSTMPredictor initialized "
            f"(seq_len={sequence_length}, features={n_features}, "
            f"units={lstm_units})"
        )

    def build_model(self) -> Sequential:
        """
        LSTM 모델 구축

        Returns:
            Keras Sequential 모델
        """
        model = Sequential()

        # 첫 번째 LSTM 레이어
        model.add(LSTM(
            units=self.lstm_units[0],
            return_sequences=True if len(self.lstm_units) > 1 else False,
            input_shape=(self.sequence_length, self.n_features)
        ))
        model.add(BatchNormalization())
        model.add(Dropout(self.dropout_rate))

        # 중간 LSTM 레이어들
        for i, units in enumerate(self.lstm_units[1:], 1):
            return_seq = i < len(self.lstm_units) - 1
            model.add(LSTM(units=units, return_sequences=return_seq))
            model.add(BatchNormalization())
            model.add(Dropout(self.dropout_rate))

        # 출력 레이어
        model.add(Dense(units=32, activation='relu'))
        model.add(Dropout(self.dropout_rate / 2))
        model.add(Dense(units=1))  # 단일 값 예측 (다음 종가)

        # 모델 컴파일
        model.compile(
            optimizer=Adam(learning_rate=self.learning_rate),
            loss='mean_squared_error',
            metrics=['mae', 'mse']
        )

        self.model = model

        logger.info(f"LSTM model built with {model.count_params()} parameters")
        return model

    def train(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_val: Optional[np.ndarray] = None,
        y_val: Optional[np.ndarray] = None,
        epochs: int = 50,
        batch_size: int = 32,
        verbose: int = 1
    ) -> dict:
        """
        모델 학습

        Args:
            X_train: 학습 데이터 (samples, sequence_length, features)
            y_train: 학습 타겟 (samples,)
            X_val: 검증 데이터 (optional)
            y_val: 검증 타겟 (optional)
            epochs: 에포크 수
            batch_size: 배치 크기
            verbose: 로그 출력 레벨

        Returns:
            학습 히스토리
        """
        if self.model is None:
            self.build_model()

        # 콜백 설정
        callbacks = [
            EarlyStopping(
                monitor='val_loss' if X_val is not None else 'loss',
                patience=10,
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

        # 검증 데이터 설정
        validation_data = None
        if X_val is not None and y_val is not None:
            validation_data = (X_val, y_val)

        logger.info(
            f"Training LSTM model: "
            f"X_train shape={X_train.shape}, y_train shape={y_train.shape}"
        )

        # 모델 학습
        history = self.model.fit(
            X_train, y_train,
            validation_data=validation_data,
            epochs=epochs,
            batch_size=batch_size,
            callbacks=callbacks,
            verbose=verbose
        )

        self.history = history.history

        logger.info("Training completed")
        return self.history

    def predict(self, X: np.ndarray) -> np.ndarray:
        """
        예측 수행

        Args:
            X: 입력 데이터 (samples, sequence_length, features)

        Returns:
            예측값 (samples,)
        """
        if self.model is None:
            raise ValueError("Model not built or loaded")

        predictions = self.model.predict(X, verbose=0)

        logger.debug(f"Predicted {len(predictions)} samples")
        return predictions.flatten()

    def predict_next(self, last_sequence: np.ndarray) -> float:
        """
        다음 시점 예측

        Args:
            last_sequence: 마지막 시퀀스 (sequence_length, features)

        Returns:
            다음 시점 예측값
        """
        if self.model is None:
            raise ValueError("Model not built or loaded")

        # (1, sequence_length, features) 형태로 변환
        input_data = last_sequence.reshape(1, self.sequence_length, self.n_features)

        prediction = self.model.predict(input_data, verbose=0)

        logger.debug(f"Next prediction: {prediction[0][0]}")
        return float(prediction[0][0])

    def predict_multi_step(
        self,
        last_sequence: np.ndarray,
        n_steps: int
    ) -> np.ndarray:
        """
        다단계 예측 (재귀적 예측)

        Args:
            last_sequence: 마지막 시퀀스 (sequence_length, features)
            n_steps: 예측할 미래 스텝 수

        Returns:
            n_steps만큼의 예측값 배열
        """
        predictions = []
        current_sequence = last_sequence.copy()

        for _ in range(n_steps):
            # 다음 값 예측
            next_pred = self.predict_next(current_sequence)
            predictions.append(next_pred)

            # 시퀀스 업데이트 (첫 번째 행 제거, 마지막에 예측값 추가)
            # 참고: 여기서는 간단히 첫 번째 특성만 업데이트
            new_row = current_sequence[-1].copy()
            new_row[0] = next_pred  # 종가 인덱스 (보통 0 또는 3)

            current_sequence = np.vstack([current_sequence[1:], new_row])

        logger.info(f"Multi-step prediction completed: {n_steps} steps")
        return np.array(predictions)

    def evaluate(
        self,
        X_test: np.ndarray,
        y_test: np.ndarray
    ) -> dict:
        """
        모델 평가

        Args:
            X_test: 테스트 데이터
            y_test: 테스트 타겟

        Returns:
            평가 메트릭 딕셔너리
        """
        if self.model is None:
            raise ValueError("Model not built or loaded")

        # 예측
        y_pred = self.predict(X_test)

        # 메트릭 계산
        mse = np.mean((y_test - y_pred) ** 2)
        mae = np.mean(np.abs(y_test - y_pred))
        rmse = np.sqrt(mse)

        # MAPE (Mean Absolute Percentage Error)
        mape = np.mean(np.abs((y_test - y_pred) / y_test)) * 100

        metrics = {
            'mse': float(mse),
            'mae': float(mae),
            'rmse': float(rmse),
            'mape': float(mape)
        }

        logger.info(f"Evaluation metrics: {metrics}")
        return metrics

    def save_model(self, filepath: str):
        """
        모델 저장

        Args:
            filepath: 저장 경로
        """
        if self.model is None:
            raise ValueError("No model to save")

        # 디렉토리 생성
        os.makedirs(os.path.dirname(filepath), exist_ok=True)

        self.model.save(filepath)
        logger.info(f"Model saved to {filepath}")

    def load_model(self, filepath: str):
        """
        모델 로드

        Args:
            filepath: 로드 경로
        """
        self.model = load_model(filepath)
        logger.info(f"Model loaded from {filepath}")

    def get_summary(self) -> str:
        """
        모델 요약 정보

        Returns:
            모델 요약 문자열
        """
        if self.model is None:
            return "Model not built"

        return self.model.summary()


# 사용 예시
if __name__ == "__main__":
    """테스트 코드"""
    # 샘플 데이터 생성
    np.random.seed(42)
    sequence_length = 60
    n_features = 5
    n_samples = 1000

    X = np.random.rand(n_samples, sequence_length, n_features)
    y = np.random.rand(n_samples)

    # 학습/검증/테스트 분할
    train_size = int(0.7 * n_samples)
    val_size = int(0.15 * n_samples)

    X_train = X[:train_size]
    y_train = y[:train_size]
    X_val = X[train_size:train_size + val_size]
    y_val = y[train_size:train_size + val_size]
    X_test = X[train_size + val_size:]
    y_test = y[train_size + val_size:]

    print("=== LSTM Predictor Test ===")
    print(f"Train: {X_train.shape}, Val: {X_val.shape}, Test: {X_test.shape}")

    # 모델 생성 및 학습
    predictor = LSTMPredictor(
        sequence_length=sequence_length,
        n_features=n_features,
        lstm_units=[128, 64, 32]
    )

    predictor.build_model()
    print("\n=== Model Summary ===")
    predictor.model.summary()

    print("\n=== Training ===")
    history = predictor.train(
        X_train, y_train,
        X_val, y_val,
        epochs=10,
        batch_size=32
    )

    print("\n=== Evaluation ===")
    metrics = predictor.evaluate(X_test, y_test)
    for metric, value in metrics.items():
        print(f"{metric.upper()}: {value:.6f}")

    print("\n=== Prediction ===")
    predictions = predictor.predict(X_test[:5])
    print(f"Predictions: {predictions}")
    print(f"Actual: {y_test[:5]}")

    # 다단계 예측
    print("\n=== Multi-step Prediction ===")
    multi_pred = predictor.predict_multi_step(X_test[0], n_steps=5)
    print(f"Multi-step predictions: {multi_pred}")
