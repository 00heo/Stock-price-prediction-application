"""
Settings Module
환경 변수 및 애플리케이션 설정 관리

Pydantic Settings를 사용하여 타입 안전성과 검증을 보장합니다.
"""

from pydantic_settings import BaseSettings
from pydantic import Field
from typing import Optional
import os


class Settings(BaseSettings):
    """
    애플리케이션 설정 클래스

    환경 변수 또는 .env 파일에서 설정을 로드합니다.
    """

    # ==================== API Keys ====================
    alpha_vantage_api_key: str = Field(
        default="",
        description="Alpha Vantage API 키"
    )

    # ==================== Application Settings ====================
    app_env: str = Field(
        default="development",
        description="애플리케이션 환경 (development/production)"
    )

    debug: bool = Field(
        default=True,
        description="디버그 모드 활성화"
    )

    log_level: str = Field(
        default="INFO",
        description="로그 레벨 (DEBUG/INFO/WARNING/ERROR)"
    )

    # ==================== FastAPI Settings ====================
    api_host: str = Field(
        default="0.0.0.0",
        description="FastAPI 서버 호스트"
    )

    api_port: int = Field(
        default=8000,
        description="FastAPI 서버 포트"
    )

    api_workers: int = Field(
        default=4,
        description="FastAPI 워커 수"
    )

    # ==================== Streamlit Settings ====================
    streamlit_port: int = Field(
        default=8501,
        description="Streamlit 대시보드 포트"
    )

    # ==================== Model Settings ====================
    model_update_interval: int = Field(
        default=3600,
        description="모델 업데이트 주기 (초)"
    )

    prediction_interval: int = Field(
        default=300,
        description="예측 주기 (초)"
    )

    lstm_sequence_length: int = Field(
        default=60,
        description="LSTM 시퀀스 길이 (time steps)"
    )

    lstm_epochs: int = Field(
        default=50,
        description="LSTM 학습 에포크 수"
    )

    transformer_epochs: int = Field(
        default=30,
        description="Transformer 학습 에포크 수"
    )

    # ==================== Data Collection Settings ====================
    data_fetch_interval: int = Field(
        default=60,
        description="데이터 수집 주기 (초)"
    )

    historical_days: int = Field(
        default=365,
        description="과거 데이터 수집 기간 (일)"
    )

    # ==================== Stock Tickers ====================
    default_tickers: list = Field(
        default=[
            # 미국 주요 지수
            "^GSPC",      # S&P 500
            "^DJI",       # Dow Jones
            "^IXIC",      # NASDAQ
            # 미국 주요 종목
            "AAPL",       # Apple
            "MSFT",       # Microsoft
            "GOOGL",      # Google
            "AMZN",       # Amazon
            "TSLA",       # Tesla
            # 한국 주요 지수
            "^KS11",      # KOSPI
            "^KQ11",      # KOSDAQ
            # 한국 주요 종목
            "005930.KS",  # 삼성전자
            "000660.KS",  # SK하이닉스
            "035420.KS",  # NAVER
            "035720.KS",  # 카카오
        ],
        description="기본 주식 티커 목록"
    )

    # ==================== Redis Settings ====================
    redis_host: str = Field(
        default="localhost",
        description="Redis 호스트"
    )

    redis_port: int = Field(
        default=6379,
        description="Redis 포트"
    )

    redis_db: int = Field(
        default=0,
        description="Redis 데이터베이스 번호"
    )

    redis_enabled: bool = Field(
        default=False,
        description="Redis 캐싱 활성화"
    )

    # ==================== Database Settings ====================
    database_url: str = Field(
        default="sqlite:///./stock_data.db",
        description="데이터베이스 URL"
    )

    class Config:
        """Pydantic 설정"""
        env_file = ".env"
        env_file_encoding = "utf-8"
        case_sensitive = False

    def get_redis_url(self) -> Optional[str]:
        """Redis URL 생성"""
        if self.redis_enabled:
            return f"redis://{self.redis_host}:{self.redis_port}/{self.redis_db}"
        return None


# 싱글톤 패턴으로 설정 인스턴스 생성
settings = Settings()


# 설정 검증 함수
def validate_settings() -> bool:
    """
    설정 검증

    Returns:
        bool: 설정이 유효한 경우 True
    """
    if settings.app_env == "production":
        if not settings.alpha_vantage_api_key:
            print("Warning: Alpha Vantage API key is not set")
            return False

    return True


if __name__ == "__main__":
    """설정 테스트"""
    print("=== Application Settings ===")
    print(f"Environment: {settings.app_env}")
    print(f"Debug Mode: {settings.debug}")
    print(f"API Host: {settings.api_host}:{settings.api_port}")
    print(f"Streamlit Port: {settings.streamlit_port}")
    print(f"Default Tickers: {settings.default_tickers}")
    print(f"Redis Enabled: {settings.redis_enabled}")

    if validate_settings():
        print("\n✓ Settings validated successfully")
    else:
        print("\n✗ Settings validation failed")
