"""
FastAPI Backend
실시간 주가 데이터 수집 및 예측을 위한 비동기 API 서버

Features:
- 실시간 주가 조회
- AI 기반 주가 예측
- 기술적 지표 제공
- 비동기 처리로 고성능 보장
- CORS 지원
"""

from fastapi import FastAPI, HTTPException, BackgroundTasks
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel
from typing import List, Dict, Optional
import asyncio
from datetime import datetime
from loguru import logger
import sys

# 로깅 설정
logger.remove()
logger.add(sys.stdout, level="INFO")

# 모듈 임포트
from data_collection import (
    YahooFinanceCollector,
    AlphaVantageCollector,
    NaverFinanceCollector
)
from config.settings import settings

# FastAPI 앱 생성
app = FastAPI(
    title="Stock Price Prediction API",
    description="실시간 주가 조회 및 AI 예측 API",
    version="1.0.0"
)

# CORS 설정
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # 프로덕션에서는 특정 origin만 허용
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# 데이터 수집기 초기화
yahoo_collector = YahooFinanceCollector()
alpha_vantage_collector = AlphaVantageCollector()
naver_collector = NaverFinanceCollector()

# 전역 캐시 (실제로는 Redis 사용 권장)
cache: Dict[str, Dict] = {}


# ==================== Pydantic 모델 ====================

class StockRequest(BaseModel):
    """주식 조회 요청 모델"""
    ticker: str


class BatchStockRequest(BaseModel):
    """다중 주식 조회 요청 모델"""
    tickers: List[str]


class PredictionRequest(BaseModel):
    """예측 요청 모델"""
    ticker: str
    days: int = 5  # 예측할 일수


# ==================== API 엔드포인트 ====================

@app.get("/")
async def root():
    """루트 엔드포인트"""
    return {
        "message": "Stock Price Prediction API",
        "version": "1.0.0",
        "status": "running",
        "timestamp": datetime.now().isoformat()
    }


@app.get("/health")
async def health_check():
    """헬스 체크"""
    return {
        "status": "healthy",
        "timestamp": datetime.now().isoformat()
    }


@app.get("/api/stock/{ticker}")
async def get_stock_realtime(ticker: str):
    """
    실시간 주가 조회 (단일 종목)

    Args:
        ticker: 주식 티커 심볼 (예: AAPL, 005930.KS)

    Returns:
        실시간 주가 데이터
    """
    try:
        logger.info(f"Fetching realtime data for {ticker}")

        # 한국 주식 판별 (.KS, .KQ 또는 6자리 숫자)
        is_korean = ticker.endswith('.KS') or ticker.endswith('.KQ') or (
            ticker.isdigit() and len(ticker) == 6
        )

        if is_korean:
            # Naver Finance 사용
            data = naver_collector.get_realtime_data(ticker)
        else:
            # Yahoo Finance 사용
            data = yahoo_collector.get_realtime_data(ticker)

        if data is None:
            raise HTTPException(status_code=404, detail=f"Stock {ticker} not found")

        # 캐시 업데이트
        cache[ticker] = {
            "data": data,
            "timestamp": datetime.now().isoformat()
        }

        return JSONResponse(content=data)

    except Exception as e:
        logger.error(f"Error fetching stock {ticker}: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/api/stocks/batch")
async def get_stocks_batch(request: BatchStockRequest):
    """
    실시간 주가 조회 (다중 종목, 비동기)

    Args:
        request: 티커 리스트

    Returns:
        다중 종목의 실시간 주가 데이터
    """
    try:
        logger.info(f"Fetching batch data for {len(request.tickers)} tickers")

        # 비동기 일괄 조회
        results = await yahoo_collector.get_batch_realtime_data_async(request.tickers)

        return JSONResponse(content=results)

    except Exception as e:
        logger.error(f"Error in batch fetch: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/api/stock/{ticker}/historical")
async def get_stock_historical(
    ticker: str,
    period: str = "1y",
    interval: str = "1d"
):
    """
    과거 주가 데이터 조회

    Args:
        ticker: 주식 티커 심볼
        period: 기간 (1d, 5d, 1mo, 3mo, 6mo, 1y, 2y, 5y, 10y, ytd, max)
        interval: 간격 (1m, 5m, 15m, 30m, 60m, 1d, 5d, 1wk, 1mo)

    Returns:
        과거 주가 데이터
    """
    try:
        logger.info(f"Fetching historical data for {ticker} (period={period})")

        df = yahoo_collector.get_historical_data(ticker, period, interval)

        if df is None:
            raise HTTPException(status_code=404, detail=f"No historical data for {ticker}")

        # DataFrame을 JSON으로 변환
        data = df.to_dict(orient='records')

        return JSONResponse(content={
            "ticker": ticker,
            "period": period,
            "interval": interval,
            "count": len(data),
            "data": data
        })

    except Exception as e:
        logger.error(f"Error fetching historical data: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/api/stock/{ticker}/company")
async def get_company_info(ticker: str):
    """
    기업 정보 조회

    Args:
        ticker: 주식 티커 심볼

    Returns:
        기업 정보
    """
    try:
        logger.info(f"Fetching company info for {ticker}")

        data = yahoo_collector.get_company_info(ticker)

        if data is None:
            raise HTTPException(status_code=404, detail=f"Company info not found for {ticker}")

        return JSONResponse(content=data)

    except Exception as e:
        logger.error(f"Error fetching company info: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/api/exchange/{from_currency}/{to_currency}")
async def get_exchange_rate(from_currency: str, to_currency: str):
    """
    환율 조회

    Args:
        from_currency: 기준 통화 (예: USD)
        to_currency: 대상 통화 (예: KRW)

    Returns:
        환율 정보
    """
    try:
        logger.info(f"Fetching exchange rate {from_currency}/{to_currency}")

        data = alpha_vantage_collector.get_exchange_rate(
            from_currency.upper(),
            to_currency.upper()
        )

        if data is None:
            raise HTTPException(status_code=404, detail="Exchange rate not found")

        return JSONResponse(content=data)

    except Exception as e:
        logger.error(f"Error fetching exchange rate: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/api/index/{index_code}")
async def get_index_data(index_code: str):
    """
    지수 데이터 조회

    Args:
        index_code: 지수 코드 (KOSPI, KOSDAQ, etc.)

    Returns:
        지수 데이터
    """
    try:
        logger.info(f"Fetching index data for {index_code}")

        data = naver_collector.get_index_data(index_code)

        if data is None:
            raise HTTPException(status_code=404, detail=f"Index {index_code} not found")

        return JSONResponse(content=data)

    except Exception as e:
        logger.error(f"Error fetching index: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/api/predict")
async def predict_stock_price(request: PredictionRequest):
    """
    주가 예측

    Args:
        request: 예측 요청 (ticker, days)

    Returns:
        예측 결과
    """
    try:
        logger.info(f"Predicting {request.ticker} for {request.days} days")

        # TODO: 실제 모델 예측 구현
        # 현재는 더미 데이터 반환
        predictions = []
        for i in range(request.days):
            predictions.append({
                "day": i + 1,
                "date": datetime.now().isoformat(),
                "predicted_price": 150.0 + i * 2.5,
                "confidence": 0.85 - i * 0.05
            })

        return JSONResponse(content={
            "ticker": request.ticker,
            "prediction_days": request.days,
            "predictions": predictions,
            "model": "LSTM",
            "generated_at": datetime.now().isoformat()
        })

    except Exception as e:
        logger.error(f"Error in prediction: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/api/cache/stats")
async def get_cache_stats():
    """캐시 통계"""
    return {
        "cache_size": len(cache),
        "cached_tickers": list(cache.keys()),
        "timestamp": datetime.now().isoformat()
    }


@app.delete("/api/cache/clear")
async def clear_cache():
    """캐시 초기화"""
    cache.clear()
    return {
        "message": "Cache cleared",
        "timestamp": datetime.now().isoformat()
    }


# ==================== 백그라운드 태스크 ====================

async def periodic_data_update():
    """주기적 데이터 업데이트 (백그라운드 태스크)"""
    while True:
        try:
            logger.info("Running periodic data update...")

            # 기본 티커들의 데이터 업데이트
            for ticker in settings.default_tickers:
                data = yahoo_collector.get_realtime_data(ticker)
                if data:
                    cache[ticker] = {
                        "data": data,
                        "timestamp": datetime.now().isoformat()
                    }

            logger.info(f"Updated {len(cache)} tickers")

            # 업데이트 주기 대기
            await asyncio.sleep(settings.data_fetch_interval)

        except Exception as e:
            logger.error(f"Error in periodic update: {e}")
            await asyncio.sleep(60)  # 에러 시 1분 대기


@app.on_event("startup")
async def startup_event():
    """서버 시작 시 실행"""
    logger.info("Starting Stock Price Prediction API...")
    logger.info(f"Environment: {settings.app_env}")
    logger.info(f"Default tickers: {settings.default_tickers}")

    # 백그라운드 태스크 시작
    # asyncio.create_task(periodic_data_update())


@app.on_event("shutdown")
async def shutdown_event():
    """서버 종료 시 실행"""
    logger.info("Shutting down Stock Price Prediction API...")


# ==================== 실행 ====================

if __name__ == "__main__":
    import uvicorn

    uvicorn.run(
        "main:app",
        host=settings.api_host,
        port=settings.api_port,
        reload=settings.debug,
        log_level=settings.log_level.lower()
    )
