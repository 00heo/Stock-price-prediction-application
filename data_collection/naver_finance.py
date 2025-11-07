"""
Naver Finance Data Collector
Naver Finance 웹 크롤링을 통한 한국 주식 데이터 수집

Features:
- 국내 주식 실시간 시세
- KOSPI/KOSDAQ 지수
- 거래량 정보
- 외국인/기관 매매 정보
- 비동기 처리 지원
"""

import requests
from bs4 import BeautifulSoup
import pandas as pd
from typing import Dict, Optional, List
from datetime import datetime
import asyncio
import aiohttp
from loguru import logger


class NaverFinanceCollector:
    """
    Naver Finance 데이터 수집 클래스

    웹 크롤링을 통해 한국 주식 시장 데이터를 수집합니다.
    """

    def __init__(self):
        """초기화"""
        self.base_url = "https://finance.naver.com"
        self.headers = {
            "User-Agent": (
                "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
                "AppleWebKit/537.36 (KHTML, like Gecko) "
                "Chrome/91.0.4472.124 Safari/537.36"
            )
        }
        logger.info("NaverFinanceCollector initialized")

    def _extract_stock_code(self, ticker: str) -> str:
        """
        티커에서 종목 코드 추출

        Args:
            ticker: 티커 심볼 (예: "005930.KS" 또는 "005930")

        Returns:
            종목 코드 (예: "005930")
        """
        # .KS, .KQ 등 제거
        if "." in ticker:
            return ticker.split(".")[0]
        return ticker

    def get_realtime_data(self, ticker: str) -> Optional[Dict]:
        """
        실시간 주가 데이터 조회

        Args:
            ticker: 종목 코드 (예: "005930" 또는 "005930.KS")

        Returns:
            실시간 데이터 딕셔너리 또는 None
        """
        try:
            code = self._extract_stock_code(ticker)
            url = f"{self.base_url}/item/main.naver?code={code}"

            response = requests.get(url, headers=self.headers, timeout=10)
            response.raise_for_status()

            soup = BeautifulSoup(response.text, 'lxml')

            # 종목명
            name_elem = soup.select_one('.wrap_company h2 a')
            name = name_elem.text.strip() if name_elem else ""

            # 현재가
            price_elem = soup.select_one('.rate_info .blind')
            if not price_elem:
                price_elem = soup.select_one('.today .blind')

            if not price_elem:
                logger.warning(f"Could not find price for {ticker}")
                return None

            price_text = price_elem.text.strip()
            price = float(price_text.replace(',', ''))

            # 전일 대비
            change_elem = soup.select_one('.rate_info .blind:nth-of-type(2)')
            change = 0.0
            if change_elem:
                change_text = change_elem.text.strip()
                change = float(change_text.replace(',', ''))

            # 등락률
            change_percent_elem = soup.select_one('.rate_info .blind:nth-of-type(3)')
            change_percent = "0%"
            if change_percent_elem:
                change_percent = change_percent_elem.text.strip()

            # 거래량
            volume_elem = soup.select_one('#_tab_cnt1 .first .blind')
            volume = 0
            if volume_elem:
                volume_text = volume_elem.text.strip()
                volume = int(volume_text.replace(',', ''))

            # 시가, 고가, 저가 (table에서 추출)
            table_data = soup.select('.today .blind')
            open_price = high_price = low_price = price

            if len(table_data) >= 4:
                try:
                    high_price = float(table_data[0].text.replace(',', ''))
                    low_price = float(table_data[1].text.replace(',', ''))
                    open_price = float(table_data[2].text.replace(',', ''))
                except (ValueError, IndexError):
                    pass

            data = {
                "ticker": ticker,
                "code": code,
                "name": name,
                "timestamp": datetime.now().isoformat(),
                "price": price,
                "open": open_price,
                "high": high_price,
                "low": low_price,
                "volume": volume,
                "change": change,
                "change_percent": change_percent,
                "currency": "KRW",
                "exchange": "KRX",
            }

            logger.debug(f"Fetched realtime data for {ticker}: {price:,}원")
            return data

        except requests.RequestException as e:
            logger.error(f"Network error fetching {ticker}: {e}")
            return None
        except Exception as e:
            logger.error(f"Error fetching realtime data for {ticker}: {e}")
            return None

    def get_index_data(self, index_code: str = "KOSPI") -> Optional[Dict]:
        """
        지수 데이터 조회

        Args:
            index_code: 지수 코드 (KOSPI, KOSDAQ, KPI200 등)

        Returns:
            지수 데이터 딕셔너리 또는 None
        """
        try:
            # 지수 코드 매핑
            code_map = {
                "KOSPI": "KOSPI",
                "KOSDAQ": "KOSDAQ",
                "KPI200": "KPI200",
            }

            code = code_map.get(index_code.upper(), index_code)
            url = f"{self.base_url}/sise/sise_index.naver?code={code}"

            response = requests.get(url, headers=self.headers, timeout=10)
            response.raise_for_status()

            soup = BeautifulSoup(response.text, 'lxml')

            # 지수값
            value_elem = soup.select_one('#now_value')
            if not value_elem:
                logger.warning(f"Could not find index value for {index_code}")
                return None

            value = float(value_elem.text.strip().replace(',', ''))

            # 전일 대비
            change_elem = soup.select_one('#change')
            change = 0.0
            if change_elem:
                change_text = change_elem.text.strip().replace(',', '')
                change = float(change_text)

            # 등락률
            percent_elem = soup.select_one('#percent')
            change_percent = "0%"
            if percent_elem:
                change_percent = percent_elem.text.strip()

            data = {
                "index": index_code,
                "timestamp": datetime.now().isoformat(),
                "value": value,
                "change": change,
                "change_percent": change_percent,
            }

            logger.debug(f"Fetched index data for {index_code}: {value:,.2f}")
            return data

        except Exception as e:
            logger.error(f"Error fetching index data for {index_code}: {e}")
            return None

    def get_foreign_institutional_trading(self, ticker: str) -> Optional[Dict]:
        """
        외국인/기관 매매 정보 조회

        Args:
            ticker: 종목 코드

        Returns:
            매매 정보 딕셔너리 또는 None
        """
        try:
            code = self._extract_stock_code(ticker)
            url = f"{self.base_url}/item/frgn.naver?code={code}"

            response = requests.get(url, headers=self.headers, timeout=10)
            response.raise_for_status()

            soup = BeautifulSoup(response.text, 'lxml')

            # 테이블에서 최신 데이터 추출
            table = soup.select_one('.type_1')
            if not table:
                logger.warning(f"Could not find trading data for {ticker}")
                return None

            rows = table.select('tr')
            if len(rows) < 2:
                return None

            # 첫 번째 데이터 행 (최신)
            latest_row = rows[1]
            cells = latest_row.select('td')

            if len(cells) < 6:
                return None

            data = {
                "ticker": ticker,
                "code": code,
                "timestamp": datetime.now().isoformat(),
                "date": cells[0].text.strip(),
                "closing_price": int(cells[1].text.strip().replace(',', '')),
                "foreign_buy": int(cells[2].text.strip().replace(',', '')),
                "foreign_sell": int(cells[3].text.strip().replace(',', '')),
                "foreign_net": int(cells[4].text.strip().replace(',', '')),
                "institutional_buy": int(cells[5].text.strip().replace(',', '')) if len(cells) > 5 else 0,
                "institutional_sell": int(cells[6].text.strip().replace(',', '')) if len(cells) > 6 else 0,
                "institutional_net": int(cells[7].text.strip().replace(',', '')) if len(cells) > 7 else 0,
            }

            logger.debug(f"Fetched trading data for {ticker}")
            return data

        except Exception as e:
            logger.error(f"Error fetching trading data for {ticker}: {e}")
            return None

    async def get_realtime_data_async(self, ticker: str) -> Optional[Dict]:
        """
        실시간 데이터 비동기 조회

        Args:
            ticker: 종목 코드

        Returns:
            실시간 데이터 딕셔너리 또는 None
        """
        try:
            code = self._extract_stock_code(ticker)
            url = f"{self.base_url}/item/main.naver?code={code}"

            async with aiohttp.ClientSession() as session:
                async with session.get(url, headers=self.headers) as response:
                    if response.status != 200:
                        logger.error(f"HTTP error {response.status} for {ticker}")
                        return None

                    html = await response.text()
                    soup = BeautifulSoup(html, 'lxml')

                    # 간단한 파싱 (동기 버전과 동일한 로직)
                    price_elem = soup.select_one('.rate_info .blind')
                    if not price_elem:
                        price_elem = soup.select_one('.today .blind')

                    if not price_elem:
                        return None

                    price = float(price_elem.text.strip().replace(',', ''))

                    data = {
                        "ticker": ticker,
                        "code": code,
                        "timestamp": datetime.now().isoformat(),
                        "price": price,
                        "currency": "KRW",
                        "exchange": "KRX",
                    }

                    logger.debug(f"Async fetched data for {ticker}: {price:,}원")
                    return data

        except Exception as e:
            logger.error(f"Error in async fetch for {ticker}: {e}")
            return None

    async def get_batch_realtime_data_async(
        self,
        tickers: List[str]
    ) -> Dict[str, Dict]:
        """
        여러 종목의 실시간 데이터 비동기 일괄 조회

        Args:
            tickers: 종목 코드 리스트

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


# 사용 예시
if __name__ == "__main__":
    """테스트 코드"""
    collector = NaverFinanceCollector()

    # 실시간 데이터 조회
    print("\n=== Realtime Data ===")
    data = collector.get_realtime_data("005930")  # 삼성전자
    if data:
        print(f"{data['name']}: {data['price']:,}원 ({data['change_percent']})")

    # 지수 데이터 조회
    print("\n=== Index Data ===")
    kospi = collector.get_index_data("KOSPI")
    if kospi:
        print(f"KOSPI: {kospi['value']:,.2f} ({kospi['change_percent']})")

    # 외국인/기관 매매 정보
    print("\n=== Foreign/Institutional Trading ===")
    trading = collector.get_foreign_institutional_trading("005930")
    if trading:
        print(f"외국인 순매수: {trading['foreign_net']:,}주")
        print(f"기관 순매수: {trading['institutional_net']:,}주")

    # 비동기 조회
    print("\n=== Async Batch Data ===")
    async def test_async():
        tickers = ["005930", "000660", "035420"]
        results = await collector.get_batch_realtime_data_async(tickers)
        for ticker, data in results.items():
            print(f"{ticker}: {data.get('price', 0):,}원")

    asyncio.run(test_async())
