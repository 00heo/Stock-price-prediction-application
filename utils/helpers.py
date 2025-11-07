"""
Helper Functions
공통 유틸리티 함수

Features:
- 데이터 포맷팅
- 입력 검증
- 시장 상태 확인
- 날짜/시간 처리
"""

import re
from typing import Optional, Tuple
from datetime import datetime, time
import pytz
from loguru import logger


def format_price(price: float, currency: str = "USD") -> str:
    """
    가격 포맷팅

    Args:
        price: 가격
        currency: 통화 (USD, KRW)

    Returns:
        포맷된 가격 문자열
    """
    if currency == "USD":
        return f"${price:,.2f}"
    elif currency == "KRW":
        return f"₩{price:,.0f}"
    else:
        return f"{price:,.2f}"


def format_volume(volume: int) -> str:
    """
    거래량 포맷팅

    Args:
        volume: 거래량

    Returns:
        포맷된 거래량 문자열
    """
    if volume >= 1_000_000_000:
        return f"{volume / 1_000_000_000:.2f}B"
    elif volume >= 1_000_000:
        return f"{volume / 1_000_000:.2f}M"
    elif volume >= 1_000:
        return f"{volume / 1_000:.2f}K"
    else:
        return str(volume)


def calculate_percentage_change(
    current: float,
    previous: float
) -> Tuple[float, str]:
    """
    변화율 계산

    Args:
        current: 현재 값
        previous: 이전 값

    Returns:
        (변화량, 변화율 문자열) 튜플
    """
    if previous == 0:
        return 0.0, "0.00%"

    change = current - previous
    percentage = (change / previous) * 100

    return change, f"{percentage:+.2f}%"


def validate_ticker(ticker: str) -> Tuple[bool, str]:
    """
    티커 심볼 검증

    Args:
        ticker: 티커 심볼

    Returns:
        (유효 여부, 메시지) 튜플
    """
    if not ticker:
        return False, "Ticker symbol is required"

    # 공백 제거
    ticker = ticker.strip().upper()

    # 길이 체크
    if len(ticker) < 1 or len(ticker) > 10:
        return False, "Ticker symbol must be 1-10 characters"

    # 미국 주식: 문자만 (예: AAPL, MSFT)
    us_pattern = re.compile(r'^[A-Z]{1,5}$')

    # 한국 주식: 6자리 숫자 또는 6자리 숫자.KS/KQ
    kr_pattern = re.compile(r'^\d{6}(\.KS|\.KQ)?$')

    # 기타: 문자 + 숫자 조합
    general_pattern = re.compile(r'^[A-Z0-9\.\-]{1,10}$')

    if us_pattern.match(ticker):
        return True, "Valid US ticker"
    elif kr_pattern.match(ticker):
        return True, "Valid Korean ticker"
    elif general_pattern.match(ticker):
        return True, "Valid ticker"
    else:
        return False, "Invalid ticker format"


def get_market_status(market: str = "US") -> dict:
    """
    시장 상태 확인

    Args:
        market: 시장 (US, KR)

    Returns:
        시장 상태 딕셔너리
    """
    now = datetime.now()

    if market == "US":
        # 미국 동부 시간
        eastern = pytz.timezone('US/Eastern')
        now_et = now.astimezone(eastern)

        # 거래 시간: 월-금 9:30 AM - 4:00 PM ET
        market_open = time(9, 30)
        market_close = time(16, 0)

        is_weekend = now_et.weekday() >= 5
        is_trading_hours = market_open <= now_et.time() <= market_close

        status = {
            "market": "US",
            "timezone": "US/Eastern",
            "current_time": now_et.strftime("%Y-%m-%d %H:%M:%S %Z"),
            "is_open": not is_weekend and is_trading_hours,
            "is_weekend": is_weekend,
            "is_trading_hours": is_trading_hours
        }

    elif market == "KR":
        # 한국 시간
        korea = pytz.timezone('Asia/Seoul')
        now_kr = now.astimezone(korea)

        # 거래 시간: 월-금 9:00 AM - 3:30 PM KST
        market_open = time(9, 0)
        market_close = time(15, 30)

        is_weekend = now_kr.weekday() >= 5
        is_trading_hours = market_open <= now_kr.time() <= market_close

        status = {
            "market": "KR",
            "timezone": "Asia/Seoul",
            "current_time": now_kr.strftime("%Y-%m-%d %H:%M:%S %Z"),
            "is_open": not is_weekend and is_trading_hours,
            "is_weekend": is_weekend,
            "is_trading_hours": is_trading_hours
        }

    else:
        status = {
            "market": market,
            "error": "Unknown market"
        }

    return status


def is_korean_ticker(ticker: str) -> bool:
    """
    한국 주식 티커 여부 확인

    Args:
        ticker: 티커 심볼

    Returns:
        한국 주식 여부
    """
    ticker = ticker.upper()

    # .KS 또는 .KQ 로 끝나는 경우
    if ticker.endswith('.KS') or ticker.endswith('.KQ'):
        return True

    # 6자리 숫자인 경우
    if ticker.isdigit() and len(ticker) == 6:
        return True

    return False


def clean_ticker(ticker: str) -> str:
    """
    티커 심볼 정제

    Args:
        ticker: 티커 심볼

    Returns:
        정제된 티커 심볼
    """
    return ticker.strip().upper()


def format_datetime(dt: datetime, format_str: str = "%Y-%m-%d %H:%M:%S") -> str:
    """
    날짜/시간 포맷팅

    Args:
        dt: datetime 객체
        format_str: 포맷 문자열

    Returns:
        포맷된 날짜/시간 문자열
    """
    return dt.strftime(format_str)


def parse_percentage(percentage_str: str) -> float:
    """
    퍼센티지 문자열 파싱

    Args:
        percentage_str: 퍼센티지 문자열 (예: "+2.5%", "-1.3%")

    Returns:
        퍼센티지 값
    """
    # % 제거 및 float 변환
    cleaned = percentage_str.replace('%', '').replace('+', '').strip()
    try:
        return float(cleaned)
    except ValueError:
        logger.warning(f"Failed to parse percentage: {percentage_str}")
        return 0.0


def safe_divide(numerator: float, denominator: float, default: float = 0.0) -> float:
    """
    안전한 나눗셈 (0으로 나누기 방지)

    Args:
        numerator: 분자
        denominator: 분모
        default: 기본값 (분모가 0일 때)

    Returns:
        나눗셈 결과
    """
    if denominator == 0:
        return default
    return numerator / denominator


def truncate_string(s: str, max_length: int = 50, suffix: str = "...") -> str:
    """
    문자열 자르기

    Args:
        s: 문자열
        max_length: 최대 길이
        suffix: 말줄임표

    Returns:
        자른 문자열
    """
    if len(s) <= max_length:
        return s
    return s[:max_length - len(suffix)] + suffix


# 사용 예시
if __name__ == "__main__":
    """테스트 코드"""

    print("=== Format Price ===")
    print(format_price(1234.56, "USD"))
    print(format_price(1234567, "KRW"))

    print("\n=== Format Volume ===")
    print(format_volume(1234567890))
    print(format_volume(1234567))
    print(format_volume(12345))

    print("\n=== Calculate Percentage Change ===")
    change, pct = calculate_percentage_change(105, 100)
    print(f"Change: {change}, Percentage: {pct}")

    print("\n=== Validate Ticker ===")
    tickers = ["AAPL", "005930", "005930.KS", "INVALID!@#", ""]
    for ticker in tickers:
        valid, msg = validate_ticker(ticker)
        print(f"{ticker}: {valid} - {msg}")

    print("\n=== Market Status ===")
    us_status = get_market_status("US")
    print(f"US Market: {us_status}")

    kr_status = get_market_status("KR")
    print(f"KR Market: {kr_status}")

    print("\n=== Is Korean Ticker ===")
    print(f"005930.KS: {is_korean_ticker('005930.KS')}")
    print(f"AAPL: {is_korean_ticker('AAPL')}")

    print("\n=== Parse Percentage ===")
    print(f"+2.5%: {parse_percentage('+2.5%')}")
    print(f"-1.3%: {parse_percentage('-1.3%')}")
