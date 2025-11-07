"""
Yahoo Finance Data Collector
yfinance 라이브러리를 사용한 실시간 주가 데이터 수집

Features:
- 실시간 가격 데이터
- 거래량 데이터
- 주요 지수 (S&P 500, NASDAQ, KOSPI 등)
- 비동기 처리 지원
"""

import yfinance as yf
import pandas as pd
from typing import List, Dict, Optional
from datetime import datetime, timedelta
import asyncio
from loguru import logger


class YahooFinanceCollector:
    """
    Yahoo Finance 데이터 수집 클래스

    yfinance API를 사용하여 글로벌 주식 시장 데이터를 수집합니다.
    """

    def __init__(self):
        """초기화"""
        logger.info("YahooFinanceCollector initialized")

    def get_realtime_data(self, ticker: str) -> Optional[Dict]:
        """
        실시간 주가 데이터 조회

        Args:
            ticker: 주식 티커 심볼 (예: "AAPL", "005930.KS")

        Returns:
            실시간 데이터 딕셔너리 또는 None
        """
        try:
            stock = yf.Ticker(ticker)
            info = stock.info

            # 최신 1일 데이터 가져오기
            hist = stock.history(period="1d", interval="1m")

            if hist.empty:
                logger.warning(f"No data available for {ticker}")
                return None

            latest = hist.iloc[-1]

            data = {
                "ticker": ticker,
                "timestamp": datetime.now().isoformat(),
                "price": float(latest["Close"]),
                "open": float(latest["Open"]),
                "high": float(latest["High"]),
                "low": float(latest["Low"]),
                "volume": int(latest["Volume"]),
                "market_cap": info.get("marketCap", 0),
                "currency": info.get("currency", "USD"),
                "exchange": info.get("exchange", ""),
            }

            logger.debug(f"Fetched realtime data for {ticker}: ${data['price']}")
            return data

        except Exception as e:
            logger.error(f"Error fetching realtime data for {ticker}: {e}")
            return None

    def get_historical_data(
        self,
        ticker: str,
        period: str = "1y",
        interval: str = "1d"
    ) -> Optional[pd.DataFrame]:
        """
        과거 주가 데이터 조회

        Args:
            ticker: 주식 티커 심볼
            period: 기간 (1d, 5d, 1mo, 3mo, 6mo, 1y, 2y, 5y, 10y, ytd, max)
            interval: 간격 (1m, 2m, 5m, 15m, 30m, 60m, 90m, 1h, 1d, 5d, 1wk, 1mo, 3mo)

        Returns:
            과거 데이터 DataFrame 또는 None
        """
        try:
            stock = yf.Ticker(ticker)
            hist = stock.history(period=period, interval=interval)

            if hist.empty:
                logger.warning(f"No historical data for {ticker}")
                return None

            # 인덱스를 timestamp 컬럼으로 변환
            hist.reset_index(inplace=True)
            hist["ticker"] = ticker

            logger.info(
                f"Fetched {len(hist)} historical records for {ticker} "
                f"(period={period}, interval={interval})"
            )

            return hist

        except Exception as e:
            logger.error(f"Error fetching historical data for {ticker}: {e}")
            return None

    def get_batch_realtime_data(self, tickers: List[str]) -> Dict[str, Dict]:
        """
        여러 종목의 실시간 데이터 일괄 조회

        Args:
            tickers: 티커 심볼 리스트

        Returns:
            {ticker: data} 형태의 딕셔너리
        """
        results = {}

        for ticker in tickers:
            data = self.get_realtime_data(ticker)
            if data:
                results[ticker] = data

        logger.info(f"Fetched realtime data for {len(results)}/{len(tickers)} tickers")
        return results

    async def get_realtime_data_async(self, ticker: str) -> Optional[Dict]:
        """
        실시간 데이터 비동기 조회

        Args:
            ticker: 주식 티커 심볼

        Returns:
            실시간 데이터 딕셔너리 또는 None
        """
        loop = asyncio.get_event_loop()
        return await loop.run_in_executor(None, self.get_realtime_data, ticker)

    async def get_batch_realtime_data_async(
        self,
        tickers: List[str]
    ) -> Dict[str, Dict]:
        """
        여러 종목의 실시간 데이터 비동기 일괄 조회

        Args:
            tickers: 티커 심볼 리스트

        Returns:
            {ticker: data} 형태의 딕셔너리
        """
        tasks = [self.get_realtime_data_async(ticker) for ticker in tickers]
        results_list = await asyncio.gather(*tasks, return_exceptions=True)

        results = {}
        for ticker, data in zip(tickers, results_list):
            if isinstance(data, Exception):
                logger.error(f"Error fetching {ticker}: {data}")
            elif data:
                results[ticker] = data

        logger.info(f"Async fetched data for {len(results)}/{len(tickers)} tickers")
        return results

    def get_company_info(self, ticker: str) -> Optional[Dict]:
        """
        기업 정보 조회

        Args:
            ticker: 주식 티커 심볼

        Returns:
            기업 정보 딕셔너리 또는 None
        """
        try:
            stock = yf.Ticker(ticker)
            info = stock.info

            data = {
                "ticker": ticker,
                "name": info.get("longName", ""),
                "sector": info.get("sector", ""),
                "industry": info.get("industry", ""),
                "country": info.get("country", ""),
                "website": info.get("website", ""),
                "description": info.get("longBusinessSummary", ""),
                "market_cap": info.get("marketCap", 0),
                "employees": info.get("fullTimeEmployees", 0),
            }

            return data

        except Exception as e:
            logger.error(f"Error fetching company info for {ticker}: {e}")
            return None


# 사용 예시
if __name__ == "__main__":
    """테스트 코드"""
    collector = YahooFinanceCollector()

    # 실시간 데이터 조회
    print("\n=== Realtime Data ===")
    data = collector.get_realtime_data("AAPL")
    if data:
        print(f"AAPL: ${data['price']}")

    # 과거 데이터 조회
    print("\n=== Historical Data ===")
    hist = collector.get_historical_data("AAPL", period="5d", interval="1d")
    if hist is not None:
        print(hist.head())

    # 여러 종목 조회
    print("\n=== Batch Data ===")
    tickers = ["AAPL", "MSFT", "GOOGL"]
    batch_data = collector.get_batch_realtime_data(tickers)
    for ticker, data in batch_data.items():
        print(f"{ticker}: ${data['price']}")

    # 비동기 조회
    print("\n=== Async Batch Data ===")
    async def test_async():
        results = await collector.get_batch_realtime_data_async(tickers)
        for ticker, data in results.items():
            print(f"{ticker}: ${data['price']}")

    asyncio.run(test_async())
