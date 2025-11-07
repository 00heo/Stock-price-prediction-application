"""
Transformer Model
Transformer 기반 주가 예측 모델

Features:
- Self-Attention 메커니즘
- 장기 의존성 학습
- 위치 인코딩
- 멀티헤드 어텐션
"""

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from typing import Tuple, Optional
from loguru import logger
import os


class PositionalEncoding(nn.Module):
    """위치 인코딩 레이어"""

    def __init__(self, d_model: int, max_len: int = 5000):
        """
        초기화

        Args:
            d_model: 모델 차원
            max_len: 최대 시퀀스 길이
        """
        super(PositionalEncoding, self).__init__()

        # 위치 인코딩 계산
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(
            torch.arange(0, d_model, 2).float() * (-np.log(10000.0) / d_model)
        )

        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)

        pe = pe.unsqueeze(0).transpose(0, 1)
        self.register_buffer('pe', pe)

    def forward(self, x):
        """
        순전파

        Args:
            x: 입력 텐서 (seq_len, batch, d_model)

        Returns:
            위치 인코딩이 추가된 텐서
        """
        return x + self.pe[:x.size(0), :]


class TransformerModel(nn.Module):
    """Transformer 기반 시계열 예측 모델"""

    def __init__(
        self,
        n_features: int,
        d_model: int = 128,
        nhead: int = 8,
        num_encoder_layers: int = 3,
        dim_feedforward: int = 512,
        dropout: float = 0.1
    ):
        """
        초기화

        Args:
            n_features: 입력 특성 수
            d_model: 모델 차원
            nhead: 어텐션 헤드 수
            num_encoder_layers: 인코더 레이어 수
            dim_feedforward: 피드포워드 네트워크 차원
            dropout: 드롭아웃 비율
        """
        super(TransformerModel, self).__init__()

        self.d_model = d_model
        self.n_features = n_features

        # 입력 임베딩
        self.input_embedding = nn.Linear(n_features, d_model)

        # 위치 인코딩
        self.pos_encoder = PositionalEncoding(d_model)

        # Transformer 인코더
        encoder_layers = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            batch_first=True
        )
        self.transformer_encoder = nn.TransformerEncoder(
            encoder_layers,
            num_layers=num_encoder_layers
        )

        # 출력 레이어
        self.decoder = nn.Sequential(
            nn.Linear(d_model, 64),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(64, 1)
        )

        self._init_weights()

    def _init_weights(self):
        """가중치 초기화"""
        for p in self.parameters():
            if p.dim() > 1:
                nn.init.xavier_uniform_(p)

    def forward(self, src):
        """
        순전파

        Args:
            src: 입력 텐서 (batch, seq_len, n_features)

        Returns:
            예측값 (batch, 1)
        """
        # 입력 임베딩
        src = self.input_embedding(src) * np.sqrt(self.d_model)

        # 위치 인코딩
        src = src.transpose(0, 1)  # (seq_len, batch, d_model)
        src = self.pos_encoder(src)
        src = src.transpose(0, 1)  # (batch, seq_len, d_model)

        # Transformer 인코더
        output = self.transformer_encoder(src)

        # 마지막 시점의 출력 사용
        output = output[:, -1, :]

        # 디코더
        output = self.decoder(output)

        return output


class TransformerPredictor:
    """
    Transformer 예측기 클래스

    시계열 주가 데이터를 Transformer로 학습하여 예측합니다.
    """

    def __init__(
        self,
        n_features: int = 5,
        d_model: int = 128,
        nhead: int = 8,
        num_encoder_layers: int = 3,
        dim_feedforward: int = 512,
        dropout: float = 0.1,
        learning_rate: float = 0.001,
        device: Optional[str] = None
    ):
        """
        초기화

        Args:
            n_features: 입력 특성 수
            d_model: 모델 차원
            nhead: 어텐션 헤드 수
            num_encoder_layers: 인코더 레이어 수
            dim_feedforward: 피드포워드 네트워크 차원
            dropout: 드롭아웃 비율
            learning_rate: 학습률
            device: 디바이스 (cuda/cpu)
        """
        self.n_features = n_features
        self.d_model = d_model
        self.nhead = nhead
        self.num_encoder_layers = num_encoder_layers
        self.dim_feedforward = dim_feedforward
        self.dropout = dropout
        self.learning_rate = learning_rate

        # 디바이스 설정
        if device is None:
            self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        else:
            self.device = torch.device(device)

        # 모델 생성
        self.model = TransformerModel(
            n_features=n_features,
            d_model=d_model,
            nhead=nhead,
            num_encoder_layers=num_encoder_layers,
            dim_feedforward=dim_feedforward,
            dropout=dropout
        ).to(self.device)

        # 옵티마이저 및 손실 함수
        self.optimizer = torch.optim.Adam(self.model.parameters(), lr=learning_rate)
        self.criterion = nn.MSELoss()

        self.history = {
            'train_loss': [],
            'val_loss': []
        }

        logger.info(
            f"TransformerPredictor initialized on {self.device} "
            f"(d_model={d_model}, nhead={nhead}, layers={num_encoder_layers})"
        )

    def train(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_val: Optional[np.ndarray] = None,
        y_val: Optional[np.ndarray] = None,
        epochs: int = 30,
        batch_size: int = 32,
        verbose: int = 1
    ) -> dict:
        """
        모델 학습

        Args:
            X_train: 학습 데이터 (samples, seq_len, features)
            y_train: 학습 타겟 (samples,)
            X_val: 검증 데이터
            y_val: 검증 타겟
            epochs: 에포크 수
            batch_size: 배치 크기
            verbose: 로그 출력 레벨

        Returns:
            학습 히스토리
        """
        # 데이터 로더 생성
        X_train_tensor = torch.FloatTensor(X_train)
        y_train_tensor = torch.FloatTensor(y_train).unsqueeze(1)

        train_dataset = TensorDataset(X_train_tensor, y_train_tensor)
        train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)

        # 검증 데이터 로더
        val_loader = None
        if X_val is not None and y_val is not None:
            X_val_tensor = torch.FloatTensor(X_val)
            y_val_tensor = torch.FloatTensor(y_val).unsqueeze(1)
            val_dataset = TensorDataset(X_val_tensor, y_val_tensor)
            val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)

        logger.info(
            f"Training Transformer: "
            f"X_train shape={X_train.shape}, y_train shape={y_train.shape}"
        )

        # 학습 루프
        for epoch in range(epochs):
            # 학습 모드
            self.model.train()
            train_loss = 0.0

            for batch_X, batch_y in train_loader:
                batch_X = batch_X.to(self.device)
                batch_y = batch_y.to(self.device)

                # 순전파
                self.optimizer.zero_grad()
                outputs = self.model(batch_X)
                loss = self.criterion(outputs, batch_y)

                # 역전파
                loss.backward()
                self.optimizer.step()

                train_loss += loss.item()

            train_loss /= len(train_loader)
            self.history['train_loss'].append(train_loss)

            # 검증
            val_loss = 0.0
            if val_loader is not None:
                self.model.eval()
                with torch.no_grad():
                    for batch_X, batch_y in val_loader:
                        batch_X = batch_X.to(self.device)
                        batch_y = batch_y.to(self.device)
                        outputs = self.model(batch_X)
                        loss = self.criterion(outputs, batch_y)
                        val_loss += loss.item()

                val_loss /= len(val_loader)
                self.history['val_loss'].append(val_loss)

            # 로그 출력
            if verbose and (epoch + 1) % 5 == 0:
                if val_loader is not None:
                    logger.info(
                        f"Epoch [{epoch + 1}/{epochs}] "
                        f"Train Loss: {train_loss:.6f}, Val Loss: {val_loss:.6f}"
                    )
                else:
                    logger.info(
                        f"Epoch [{epoch + 1}/{epochs}] Train Loss: {train_loss:.6f}"
                    )

        logger.info("Training completed")
        return self.history

    def predict(self, X: np.ndarray) -> np.ndarray:
        """
        예측 수행

        Args:
            X: 입력 데이터 (samples, seq_len, features)

        Returns:
            예측값 (samples,)
        """
        self.model.eval()

        X_tensor = torch.FloatTensor(X).to(self.device)

        with torch.no_grad():
            predictions = self.model(X_tensor)

        predictions = predictions.cpu().numpy().flatten()

        logger.debug(f"Predicted {len(predictions)} samples")
        return predictions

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
        y_pred = self.predict(X_test)

        mse = np.mean((y_test - y_pred) ** 2)
        mae = np.mean(np.abs(y_test - y_pred))
        rmse = np.sqrt(mse)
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
        os.makedirs(os.path.dirname(filepath), exist_ok=True)

        torch.save({
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'history': self.history,
        }, filepath)

        logger.info(f"Model saved to {filepath}")

    def load_model(self, filepath: str):
        """
        모델 로드

        Args:
            filepath: 로드 경로
        """
        checkpoint = torch.load(filepath, map_location=self.device)

        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        self.history = checkpoint.get('history', {'train_loss': [], 'val_loss': []})

        logger.info(f"Model loaded from {filepath}")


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

    print("=== Transformer Predictor Test ===")
    print(f"Train: {X_train.shape}, Val: {X_val.shape}, Test: {X_test.shape}")

    # 모델 생성 및 학습
    predictor = TransformerPredictor(
        n_features=n_features,
        d_model=128,
        nhead=8,
        num_encoder_layers=3
    )

    print("\n=== Training ===")
    history = predictor.train(
        X_train, y_train,
        X_val, y_val,
        epochs=20,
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
