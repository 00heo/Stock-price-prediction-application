"""
Alpha Vantage Data Collector
Alpha Vantage API를 사용한 금융 데이터 수집

Features:
- 실시간 주가 데이터
- 기술적 지표 (RSI, MACD, SMA, EMA 등)
- 외환 환율 데이터
- 원자재 가격 (금, 은, 원유 등)
- 비동기 처리 지원
"""

from alpha_vantage.timeseries import TimeSeries
from alpha_vantage.techindicators import TechIndicators
from alpha_vantage.foreignexchange import ForeignExchange
import pandas as pd
from typing import Dict, Optional, Tuple
from datetime import datetime
import asyncio
import aiohttp
from loguru import logger
from config.settings import settings


class AlphaVantageCollector:
    """
    Alpha Vantage 데이터 수집 클래스

    Alpha Vantage API를 사용하여 주가, 기술적 지표, 환율 등을 수집합니다.
    """

    def __init__(self, api_key: Optional[str] = None):
        """
        초기화

        Args:
            api_key: Alpha Vantage API 키 (None이면 설정에서 로드)
        """
        self.api_key = api_key or settings.alpha_vantage_api_key

        if not self.api_key:
            logger.warning("Alpha Vantage API key not set")

        self.ts = TimeSeries(key=self.api_key, output_format='pandas')
        self.ti = TechIndicators(key=self.api_key, output_format='pandas')
        self.fx = ForeignExchange(key=self.api_key, output_format='pandas')

        self.base_url = "https://www.alphavantage.co/query"

        logger.info("AlphaVantageCollector initialized")

    def get_realtime_quote(self, symbol: str) -> Optional[Dict]:
        """
        실시간 시세 조회

        Args:
            symbol: 주식 심볼 (예: "AAPL")

        Returns:
            실시간 시세 딕셔너리 또는 None
        """
        try:
            data, _ = self.ts.get_quote_endpoint(symbol)

            quote = {
                "symbol": symbol,
                "timestamp": datetime.now().isoformat(),
                "price": float(data["05. price"].iloc[0]),
                "open": float(data["02. open"].iloc[0]),
                "high": float(data["03. high"].iloc[0]),
                "low": float(data["04. low"].iloc[0]),
                "volume": int(data["06. volume"].iloc[0]),
                "latest_trading_day": data["07. latest trading day"].iloc[0],
                "previous_close": float(data["08. previous close"].iloc[0]),
                "change": float(data["09. change"].iloc[0]),
                "change_percent": data["10. change percent"].iloc[0],
            }

            logger.debug(f"Fetched quote for {symbol}: ${quote['price']}")
            return quote

        except Exception as e:
            logger.error(f"Error fetching quote for {symbol}: {e}")
            return None

    def get_intraday_data(
        self,
        symbol: str,
        interval: str = "5min"
    ) -> Optional[pd.DataFrame]:
        """
        인트라데이 데이터 조회

        Args:
            symbol: 주식 심볼
            interval: 간격 (1min, 5min, 15min, 30min, 60min)

        Returns:
            인트라데이 데이터 DataFrame 또는 None
        """
        try:
            data, _ = self.ts.get_intraday(
                symbol=symbol,
                interval=interval,
                outputsize='full'
            )

            data.reset_index(inplace=True)
            data.columns = ['timestamp', 'open', 'high', 'low', 'close', 'volume']
            data['symbol'] = symbol

            logger.info(f"Fetched {len(data)} intraday records for {symbol}")
            return data

        except Exception as e:
            logger.error(f"Error fetching intraday data for {symbol}: {e}")
            return None

    def get_daily_data(
        self,
        symbol: str,
        outputsize: str = "compact"
    ) -> Optional[pd.DataFrame]:
        """
        일별 데이터 조회

        Args:
            symbol: 주식 심볼
            outputsize: 출력 크기 (compact=100일, full=전체)

        Returns:
            일별 데이터 DataFrame 또는 None
        """
        try:
            data, _ = self.ts.get_daily(symbol=symbol, outputsize=outputsize)

            data.reset_index(inplace=True)
            data.columns = ['date', 'open', 'high', 'low', 'close', 'volume']
            data['symbol'] = symbol

            logger.info(f"Fetched {len(data)} daily records for {symbol}")
            return data

        except Exception as e:
            logger.error(f"Error fetching daily data for {symbol}: {e}")
            return None

    def get_technical_indicator(
        self,
        symbol: str,
        indicator: str,
        interval: str = "daily",
        time_period: int = 14
    ) -> Optional[pd.DataFrame]:
        """
        기술적 지표 조회

        Args:
            symbol: 주식 심볼
            indicator: 지표 종류 (RSI, MACD, SMA, EMA 등)
            interval: 간격 (1min, 5min, 15min, 30min, 60min, daily, weekly, monthly)
            time_period: 기간 (기본값: 14)

        Returns:
            기술적 지표 DataFrame 또는 None
        """
        try:
            indicator_map = {
                'RSI': self.ti.get_rsi,
                'MACD': self.ti.get_macd,
                'SMA': self.ti.get_sma,
                'EMA': self.ti.get_ema,
                'BBANDS': self.ti.get_bbands,
                'ADX': self.ti.get_adx,
                'CCI': self.ti.get_cci,
                'STOCH': self.ti.get_stoch,
            }

            if indicator not in indicator_map:
                logger.error(f"Unsupported indicator: {indicator}")
                return None

            func = indicator_map[indicator]

            if indicator == 'MACD':
                data, _ = func(symbol=symbol, interval=interval)
            else:
                data, _ = func(
                    symbol=symbol,
                    interval=interval,
                    time_period=time_period
                )

            data.reset_index(inplace=True)
            data['symbol'] = symbol

            logger.info(f"Fetched {indicator} for {symbol}")
            return data

        except Exception as e:
            logger.error(f"Error fetching {indicator} for {symbol}: {e}")
            return None

    def get_exchange_rate(
        self,
        from_currency: str,
        to_currency: str
    ) -> Optional[Dict]:
        """
        환율 조회

        Args:
            from_currency: 기준 통화 (예: "USD")
            to_currency: 대상 통화 (예: "KRW")

        Returns:
            환율 데이터 딕셔너리 또는 None
        """
        try:
            data, _ = self.fx.get_currency_exchange_rate(
                from_currency=from_currency,
                to_currency=to_currency
            )

            rate = {
                "from_currency": from_currency,
                "to_currency": to_currency,
                "rate": float(data["5. Exchange Rate"].iloc[0]),
                "timestamp": data["6. Last Refreshed"].iloc[0],
                "timezone": data["7. Time Zone"].iloc[0],
            }

            logger.debug(
                f"Fetched exchange rate {from_currency}/{to_currency}: "
                f"{rate['rate']}"
            )
            return rate

        except Exception as e:
            logger.error(
                f"Error fetching exchange rate {from_currency}/{to_currency}: {e}"
            )
            return None

    async def get_realtime_quote_async(self, symbol: str) -> Optional[Dict]:
        """
        실시간 시세 비동기 조회

        Args:
            symbol: 주식 심볼

        Returns:
            실시간 시세 딕셔너리 또는 None
        """
        try:
            params = {
                "function": "GLOBAL_QUOTE",
                "symbol": symbol,
                "apikey": self.api_key
            }

            async with aiohttp.ClientSession() as session:
                async with session.get(self.base_url, params=params) as response:
                    if response.status != 200:
                        logger.error(f"HTTP error {response.status} for {symbol}")
                        return None

                    data = await response.json()

                    if "Global Quote" not in data:
                        logger.error(f"Invalid response for {symbol}")
                        return None

                    quote_data = data["Global Quote"]

                    quote = {
                        "symbol": symbol,
                        "timestamp": datetime.now().isoformat(),
                        "price": float(quote_data.get("05. price", 0)),
                        "open": float(quote_data.get("02. open", 0)),
                        "high": float(quote_data.get("03. high", 0)),
                        "low": float(quote_data.get("04. low", 0)),
                        "volume": int(quote_data.get("06. volume", 0)),
                        "latest_trading_day": quote_data.get("07. latest trading day", ""),
                        "previous_close": float(quote_data.get("08. previous close", 0)),
                        "change": float(quote_data.get("09. change", 0)),
                        "change_percent": quote_data.get("10. change percent", ""),
                    }

                    logger.debug(f"Async fetched quote for {symbol}: ${quote['price']}")
                    return quote

        except Exception as e:
            logger.error(f"Error in async quote fetch for {symbol}: {e}")
            return None


# 사용 예시
if __name__ == "__main__":
    """테스트 코드"""
    # API 키 설정 필요
    collector = AlphaVantageCollector()

    # 실시간 시세 조회
    print("\n=== Realtime Quote ===")
    quote = collector.get_realtime_quote("AAPL")
    if quote:
        print(f"AAPL: ${quote['price']} ({quote['change_percent']})")

    # 인트라데이 데이터
    print("\n=== Intraday Data ===")
    intraday = collector.get_intraday_data("AAPL", interval="5min")
    if intraday is not None:
        print(intraday.head())

    # 기술적 지표
    print("\n=== Technical Indicators ===")
    rsi = collector.get_technical_indicator("AAPL", "RSI", interval="daily")
    if rsi is not None:
        print(rsi.head())

    # 환율
    print("\n=== Exchange Rate ===")
    rate = collector.get_exchange_rate("USD", "KRW")
    if rate:
        print(f"USD/KRW: {rate['rate']}")
