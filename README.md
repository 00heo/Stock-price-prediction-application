# 📈 Stock Price Prediction Dashboard

국내외 주요 주가를 실시간으로 조회하고, AI 딥러닝 모델을 통해 향후 변동을 예측하는 웹 애플리케이션 대시보드입니다.

## 🎯 주요 기능

- **실시간 주가 조회**: Yahoo Finance, Alpha Vantage, Naver Finance API를 통한 글로벌 주가 데이터 수집
- **AI 예측 모델**: LSTM 및 Transformer 기반 딥러닝 모델로 단기/중기 주가 예측
- **기술적 지표**: RSI, MACD, Bollinger Bands 등 다양한 기술적 지표 제공
- **인터랙티브 대시보드**: Streamlit 기반의 직관적이고 실시간으로 업데이트되는 UI
- **비동기 처리**: FastAPI를 활용한 고성능 비동기 백엔드

## 🏗️ 시스템 아키텍처

```
┌─────────────────────────────────────────────────────────────┐
│                     Data Ingestion Layer                     │
├─────────────────────────────────────────────────────────────┤
│  Yahoo Finance  │  Alpha Vantage  │  Naver Finance           │
│  (Global Stock) │  (Forex, Tech)  │  (Korean Stock)          │
└─────────────┬───────────────────────────────┬───────────────┘
              │                               │
              ▼                               ▼
┌─────────────────────────────────────────────────────────────┐
│                  Data Processing Layer                       │
├─────────────────────────────────────────────────────────────┤
│  • Data Preprocessing (Normalization, Cleaning)              │
│  • Feature Engineering (Technical Indicators)                │
│  • Sequence Generation (for LSTM/Transformer)                │
└─────────────────────────┬───────────────────────────────────┘
                          │
                          ▼
┌─────────────────────────────────────────────────────────────┐
│                      Model Layer                             │
├─────────────────────────────────────────────────────────────┤
│  • LSTM Model (Short-term Prediction)                        │
│  • Transformer Model (Medium-term Prediction)                │
│  • Model Training & Update (Scheduled)                       │
└─────────────────────────┬───────────────────────────────────┘
                          │
                          ▼
┌─────────────────────────────────────────────────────────────┐
│                    API Layer (FastAPI)                       │
├─────────────────────────────────────────────────────────────┤
│  • RESTful API Endpoints (Async)                             │
│  • Real-time Data Streaming                                  │
│  • Prediction Service                                        │
└─────────────────────────┬───────────────────────────────────┘
                          │
                          ▼
┌─────────────────────────────────────────────────────────────┐
│                 UI Layer (Streamlit)                         │
├─────────────────────────────────────────────────────────────┤
│  • Interactive Dashboard                                     │
│  • Real-time Charts (Plotly)                                 │
│  • Prediction Visualization                                  │
└─────────────────────────────────────────────────────────────┘
```

## 📁 프로젝트 구조

```
Stock-price-prediction-application/
├── config/                      # 설정 관리
│   ├── __init__.py
│   └── settings.py             # 환경 변수 및 설정
├── data_collection/            # 데이터 수집
│   ├── __init__.py
│   ├── yahoo_finance.py        # Yahoo Finance API
│   ├── alpha_vantage.py        # Alpha Vantage API
│   └── naver_finance.py        # Naver Finance 크롤링
├── data_processing/            # 데이터 처리
│   ├── __init__.py
│   ├── preprocessor.py         # 전처리 (정규화, 결측치 처리)
│   └── feature_engineering.py  # 피처 엔지니어링
├── models/                     # AI 모델
│   ├── __init__.py
│   ├── lstm_model.py           # LSTM 예측 모델
│   ├── transformer_model.py    # Transformer 예측 모델
│   └── model_trainer.py        # 모델 학습/업데이트
├── api/                        # FastAPI 백엔드
│   ├── __init__.py
│   └── main.py                 # API 엔드포인트
├── dashboard/                  # Streamlit 대시보드
│   ├── __init__.py
│   └── app.py                  # 대시보드 UI
├── utils/                      # 유틸리티
│   ├── __init__.py
│   └── helpers.py              # 헬퍼 함수
├── requirements.txt            # 의존성 패키지
├── .env.example                # 환경 변수 템플릿
└── README.md                   # 프로젝트 문서
```

## 🚀 빠른 시작

### 1. 환경 설정

```bash
# 저장소 클론
git clone <repository-url>
cd Stock-price-prediction-application

# 가상환경 생성 및 활성화
python -m venv venv
source venv/bin/activate  # Windows: venv\Scripts\activate

# 의존성 설치
pip install -r requirements.txt
```

### 2. 환경 변수 설정

```bash
# .env 파일 생성
cp .env.example .env

# .env 파일 편집하여 API 키 입력
# ALPHA_VANTAGE_API_KEY=your_api_key_here
```

### 3. 애플리케이션 실행

#### 옵션 1: Streamlit 대시보드만 실행

```bash
streamlit run dashboard/app.py
```

브라우저에서 `http://localhost:8501` 접속

#### 옵션 2: FastAPI 백엔드 + Streamlit 대시보드

```bash
# 터미널 1: FastAPI 서버 실행
python api/main.py
# 또는
uvicorn api.main:app --reload --host 0.0.0.0 --port 8000

# 터미널 2: Streamlit 대시보드 실행
streamlit run dashboard/app.py
```

- FastAPI 문서: `http://localhost:8000/docs`
- Streamlit 대시보드: `http://localhost:8501`

## 📊 데이터 수집

### 지원 데이터 소스

1. **Yahoo Finance** (`data_collection/yahoo_finance.py`)
   - 글로벌 주식 데이터
   - 실시간 시세, 과거 데이터
   - 주요 지수 (S&P 500, NASDAQ, KOSPI 등)

2. **Alpha Vantage** (`data_collection/alpha_vantage.py`)
   - 기술적 지표 (RSI, MACD, Bollinger Bands)
   - 외환 환율 데이터
   - 원자재 가격

3. **Naver Finance** (`data_collection/naver_finance.py`)
   - 한국 주식 시장 데이터
   - KOSPI/KOSDAQ 지수
   - 외국인/기관 매매 정보

### 사용 예시

```python
from data_collection import YahooFinanceCollector

# 실시간 데이터 조회
collector = YahooFinanceCollector()
data = collector.get_realtime_data("AAPL")
print(f"AAPL 현재가: ${data['price']}")

# 과거 데이터 조회
hist_data = collector.get_historical_data("AAPL", period="1y")
```

## 🧠 AI 모델

### LSTM 모델 (`models/lstm_model.py`)

- **용도**: 단기 예측 (1-7일)
- **구조**: 다층 LSTM + Dropout + BatchNormalization
- **입력**: 과거 60일 시계열 데이터
- **출력**: 다음 날 종가 예측

```python
from models import LSTMPredictor

predictor = LSTMPredictor(
    sequence_length=60,
    n_features=5,
    lstm_units=[128, 64, 32]
)

# 모델 학습
predictor.train(X_train, y_train, X_val, y_val, epochs=50)

# 예측
predictions = predictor.predict(X_test)
```

### Transformer 모델 (`models/transformer_model.py`)

- **용도**: 중기 예측 (7-30일)
- **구조**: Multi-head Attention + Positional Encoding
- **특징**: 장기 의존성 학습에 강점
- **입력**: 시계열 데이터
- **출력**: 미래 가격 예측

```python
from models import TransformerPredictor

predictor = TransformerPredictor(
    n_features=5,
    d_model=128,
    nhead=8
)

predictor.train(X_train, y_train, X_val, y_val, epochs=30)
```

## 🔧 데이터 처리

### 전처리 (`data_processing/preprocessor.py`)

- **정규화**: MinMaxScaler, StandardScaler, RobustScaler
- **결측치 처리**: Forward fill, Backward fill, Interpolation
- **이상치 제거**: IQR, Z-score 방법
- **시퀀스 생성**: LSTM/Transformer용 시계열 시퀀스

```python
from data_processing import DataPreprocessor

preprocessor = DataPreprocessor(
    scaler_type="minmax",
    sequence_length=60
)

# 데이터 전처리
scaled_data = preprocessor.process_realtime_data(df, is_training=True)

# 시퀀스 생성
X, y = preprocessor.create_sequences(scaled_data)
```

### 피처 엔지니어링 (`data_processing/feature_engineering.py`)

자동으로 다양한 기술적 지표 생성:

- **가격 기반**: 가격 변화율, 로그 수익률
- **이동평균**: SMA, EMA (5, 10, 20, 50, 200일)
- **기술적 지표**: RSI, MACD, Bollinger Bands, Stochastic, ADX, CCI, ATR, OBV
- **모멘텀**: ROC, Momentum
- **시간 피처**: 월, 요일, 분기 등

```python
from data_processing import FeatureEngineer

engineer = FeatureEngineer()

# 모든 피처 추가
df_with_features = engineer.add_all_features(df)

print(f"생성된 피처 수: {len(df_with_features.columns)}")
```

## 🌐 API 엔드포인트

### 주요 엔드포인트

| Method | Endpoint | Description |
|--------|----------|-------------|
| GET | `/api/stock/{ticker}` | 실시간 주가 조회 |
| POST | `/api/stocks/batch` | 다중 종목 조회 (비동기) |
| GET | `/api/stock/{ticker}/historical` | 과거 데이터 조회 |
| GET | `/api/stock/{ticker}/company` | 기업 정보 조회 |
| GET | `/api/exchange/{from}/{to}` | 환율 조회 |
| POST | `/api/predict` | AI 주가 예측 |

### API 사용 예시

```bash
# 실시간 주가 조회
curl http://localhost:8000/api/stock/AAPL

# 과거 데이터 조회
curl "http://localhost:8000/api/stock/AAPL/historical?period=1y&interval=1d"

# AI 예측
curl -X POST http://localhost:8000/api/predict \
  -H "Content-Type: application/json" \
  -d '{"ticker": "AAPL", "days": 5}'
```

API 문서: `http://localhost:8000/docs` (FastAPI Swagger UI)

## 📱 대시보드 기능

### 주요 기능

1. **실시간 주가 모니터링**
   - 현재가, 시가, 고가, 저가, 거래량
   - 변화량 및 변화율 표시
   - 자동 새로고침 옵션

2. **차트 시각화**
   - 캔들스틱 차트
   - 거래량 차트
   - 기술적 지표 차트
   - 인터랙티브 Plotly 차트

3. **AI 예측**
   - LSTM/Transformer 모델 선택
   - 예측 기간 설정 (1-30일)
   - 예측 결과 시각화

4. **다중 종목 지원**
   - 미국 주식 (AAPL, MSFT, GOOGL 등)
   - 한국 주식 (삼성전자, SK하이닉스 등)
   - 빠른 접근 프리셋

## ⚙️ 설정

### 환경 변수 (`.env`)

```bash
# API Keys
ALPHA_VANTAGE_API_KEY=your_api_key_here

# Application
APP_ENV=development
DEBUG=True
LOG_LEVEL=INFO

# API Server
API_HOST=0.0.0.0
API_PORT=8000

# Model Settings
MODEL_UPDATE_INTERVAL=3600      # 1시간마다 모델 업데이트
PREDICTION_INTERVAL=300         # 5분마다 예측
LSTM_SEQUENCE_LENGTH=60
LSTM_EPOCHS=50

# Data Collection
DATA_FETCH_INTERVAL=60          # 1분마다 데이터 수집
HISTORICAL_DAYS=365
```

### 모델 업데이트 전략

- **주기적 재학습**: 1시간마다 새로운 데이터로 모델 재학습
- **예측 주기**: 5분마다 최신 데이터로 예측 수행
- **모델 검증**: 학습 완료 후 테스트 데이터로 성능 평가
- **자동 저장**: 최상의 성능 모델 자동 저장

## 🧪 테스트

각 모듈은 독립적으로 테스트 가능합니다:

```bash
# 데이터 수집 테스트
python data_collection/yahoo_finance.py

# 데이터 처리 테스트
python data_processing/preprocessor.py
python data_processing/feature_engineering.py

# 모델 테스트
python models/lstm_model.py
python models/transformer_model.py

# 유틸리티 테스트
python utils/helpers.py
```

## 📝 개발 초기 설정

현재 버전은 **아키텍처 완성도**를 우선으로 개발되었습니다:

- ✅ 모듈화된 구조
- ✅ 비동기 처리 지원
- ✅ 실시간 데이터 수집
- ✅ AI 모델 프레임워크
- ✅ 대시보드 UI

향후 개선 사항:
- 모델 성능 최적화 (하이퍼파라미터 튜닝)
- 더 많은 피처 추가
- 모델 앙상블
- 백테스팅 기능
- 알림 기능

## 🛠️ 기술 스택

- **Backend**: FastAPI, Uvicorn (비동기 처리)
- **Frontend**: Streamlit (대시보드)
- **ML/DL**: TensorFlow/Keras (LSTM), PyTorch (Transformer)
- **Data**: Pandas, NumPy, scikit-learn
- **Visualization**: Plotly, Matplotlib, Seaborn
- **Data Collection**: yfinance, alpha_vantage, BeautifulSoup
- **Utils**: Pydantic, Loguru, python-dotenv

## 📄 라이선스

MIT License

## 👥 기여

이슈 및 PR은 언제나 환영합니다!

## 📞 문의

프로젝트 관련 문의사항이 있으시면 이슈를 등록해주세요.

---

**주의사항**:
- 본 애플리케이션의 예측 결과는 투자 조언이 아닙니다.
- 실제 투자 시에는 반드시 본인의 판단과 책임 하에 결정하시기 바랍니다.
- Alpha Vantage API는 무료 플랜의 경우 API 호출 제한이 있습니다 (5 calls/min, 500 calls/day).
