"""
Streamlit Dashboard
실시간 주가 조회 및 AI 예측 대시보드

Features:
- 실시간 주가 차트
- AI 예측 시각화
- 기술적 지표 표시
- 다중 종목 비교
- 인터랙티브 UI
"""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
from datetime import datetime, timedelta
import sys
import os

# 상위 디렉토리를 path에 추가
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from data_collection import YahooFinanceCollector, NaverFinanceCollector
from data_processing import FeatureEngineer
from config.settings import settings

# 페이지 설정
st.set_page_config(
    page_title="Stock Price Prediction Dashboard",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded"
)

# 커스텀 CSS
st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        font-weight: bold;
        color: #1f77b4;
        text-align: center;
        margin-bottom: 1rem;
    }
    .metric-card {
        background-color: #f0f2f6;
        padding: 1rem;
        border-radius: 0.5rem;
        margin: 0.5rem 0;
    }
    .positive {
        color: #00ff00;
    }
    .negative {
        color: #ff0000;
    }
</style>
""", unsafe_allow_html=True)

# 데이터 수집기 초기화
@st.cache_resource
def init_collectors():
    """데이터 수집기 초기화"""
    return {
        'yahoo': YahooFinanceCollector(),
        'naver': NaverFinanceCollector(),
        'feature_engineer': FeatureEngineer()
    }

collectors = init_collectors()


# ==================== 헬퍼 함수 ====================

@st.cache_data(ttl=60)
def fetch_realtime_data(ticker: str):
    """실시간 데이터 조회 (캐싱)"""
    # 한국 주식 판별
    is_korean = ticker.endswith('.KS') or ticker.endswith('.KQ') or (
        ticker.isdigit() and len(ticker) == 6
    )

    if is_korean:
        return collectors['naver'].get_realtime_data(ticker)
    else:
        return collectors['yahoo'].get_realtime_data(ticker)


@st.cache_data(ttl=300)
def fetch_historical_data(ticker: str, period: str = "1y"):
    """과거 데이터 조회 (캐싱)"""
    return collectors['yahoo'].get_historical_data(ticker, period=period)


def create_candlestick_chart(df: pd.DataFrame, ticker: str):
    """캔들스틱 차트 생성"""
    fig = go.Figure(data=[go.Candlestick(
        x=df['Date'] if 'Date' in df.columns else df.index,
        open=df['Open'],
        high=df['High'],
        low=df['Low'],
        close=df['Close'],
        name=ticker
    )])

    fig.update_layout(
        title=f'{ticker} Price Chart',
        yaxis_title='Price',
        xaxis_title='Date',
        height=500,
        template='plotly_white'
    )

    return fig


def create_volume_chart(df: pd.DataFrame, ticker: str):
    """거래량 차트 생성"""
    fig = go.Figure()

    # 색상 설정 (상승: 녹색, 하락: 빨강)
    colors = ['green' if close >= open else 'red'
              for close, open in zip(df['Close'], df['Open'])]

    fig.add_trace(go.Bar(
        x=df['Date'] if 'Date' in df.columns else df.index,
        y=df['Volume'],
        marker_color=colors,
        name='Volume'
    ))

    fig.update_layout(
        title=f'{ticker} Trading Volume',
        yaxis_title='Volume',
        xaxis_title='Date',
        height=300,
        template='plotly_white'
    )

    return fig


def create_technical_indicators_chart(df: pd.DataFrame, ticker: str):
    """기술적 지표 차트 생성"""
    # Feature engineering
    df_with_features = collectors['feature_engineer'].add_moving_averages(
        df.copy(),
        windows=[20, 50]
    )

    fig = go.Figure()

    # 종가
    fig.add_trace(go.Scatter(
        x=df_with_features['Date'] if 'Date' in df_with_features.columns else df_with_features.index,
        y=df_with_features['Close'],
        mode='lines',
        name='Close',
        line=dict(color='blue', width=2)
    ))

    # 이동평균선
    if 'sma_20' in df_with_features.columns:
        fig.add_trace(go.Scatter(
            x=df_with_features['Date'] if 'Date' in df_with_features.columns else df_with_features.index,
            y=df_with_features['sma_20'],
            mode='lines',
            name='SMA 20',
            line=dict(color='orange', width=1)
        ))

    if 'sma_50' in df_with_features.columns:
        fig.add_trace(go.Scatter(
            x=df_with_features['Date'] if 'Date' in df_with_features.columns else df_with_features.index,
            y=df_with_features['sma_50'],
            mode='lines',
            name='SMA 50',
            line=dict(color='red', width=1)
        ))

    fig.update_layout(
        title=f'{ticker} Technical Indicators',
        yaxis_title='Price',
        xaxis_title='Date',
        height=500,
        template='plotly_white',
        hovermode='x unified'
    )

    return fig


# ==================== 메인 대시보드 ====================

def main():
    """메인 대시보드"""

    # 헤더
    st.markdown('<h1 class="main-header">📈 Stock Price Prediction Dashboard</h1>',
                unsafe_allow_html=True)

    # 사이드바
    st.sidebar.header("⚙️ Settings")

    # 종목 선택
    ticker_input = st.sidebar.text_input(
        "Ticker Symbol",
        value="AAPL",
        help="Enter stock ticker (e.g., AAPL, 005930.KS)"
    )

    # 기간 선택
    period = st.sidebar.selectbox(
        "Time Period",
        options=["1mo", "3mo", "6mo", "1y", "2y", "5y"],
        index=3
    )

    # 새로고침 버튼
    refresh = st.sidebar.button("🔄 Refresh Data")

    # 자동 새로고침 (선택적)
    auto_refresh = st.sidebar.checkbox("Auto Refresh (30s)", value=False)

    st.sidebar.markdown("---")

    # 프리셋 종목
    st.sidebar.subheader("📊 Quick Access")
    preset_tickers = {
        "🇺🇸 US Stocks": ["AAPL", "MSFT", "GOOGL", "AMZN", "TSLA"],
        "🇰🇷 Korean Stocks": ["005930.KS", "000660.KS", "035420.KS", "035720.KS"]
    }

    for category, tickers in preset_tickers.items():
        st.sidebar.markdown(f"**{category}**")
        cols = st.sidebar.columns(len(tickers))
        for i, ticker in enumerate(tickers):
            if cols[i].button(ticker.split('.')[0][:6], key=ticker):
                ticker_input = ticker
                st.rerun()

    # 메인 컨텐츠
    if ticker_input:
        # 실시간 데이터 조회
        with st.spinner(f"Fetching data for {ticker_input}..."):
            realtime_data = fetch_realtime_data(ticker_input)
            historical_data = fetch_historical_data(ticker_input, period)

        if realtime_data:
            # 상단 메트릭
            st.subheader(f"📊 {ticker_input} - Real-time Data")

            col1, col2, col3, col4, col5 = st.columns(5)

            price = realtime_data.get('price', 0)
            change = realtime_data.get('change', 0)
            change_pct = realtime_data.get('change_percent', '0%')

            # 가격 상승/하락에 따른 색상
            price_color = "positive" if change >= 0 else "negative"

            with col1:
                st.metric(
                    label="Current Price",
                    value=f"${price:,.2f}" if realtime_data.get('currency') == 'USD' else f"{price:,.0f}원",
                    delta=f"{change:+.2f} ({change_pct})"
                )

            with col2:
                st.metric(
                    label="Open",
                    value=f"${realtime_data.get('open', 0):,.2f}" if realtime_data.get('currency') == 'USD' else f"{realtime_data.get('open', 0):,.0f}원"
                )

            with col3:
                st.metric(
                    label="High",
                    value=f"${realtime_data.get('high', 0):,.2f}" if realtime_data.get('currency') == 'USD' else f"{realtime_data.get('high', 0):,.0f}원"
                )

            with col4:
                st.metric(
                    label="Low",
                    value=f"${realtime_data.get('low', 0):,.2f}" if realtime_data.get('currency') == 'USD' else f"{realtime_data.get('low', 0):,.0f}원"
                )

            with col5:
                st.metric(
                    label="Volume",
                    value=f"{realtime_data.get('volume', 0):,}"
                )

            st.markdown("---")

            # 차트 탭
            tab1, tab2, tab3, tab4 = st.tabs([
                "📈 Price Chart",
                "📊 Technical Indicators",
                "📉 Volume",
                "🤖 AI Prediction"
            ])

            with tab1:
                if historical_data is not None:
                    st.plotly_chart(
                        create_candlestick_chart(historical_data, ticker_input),
                        use_container_width=True
                    )
                else:
                    st.warning("No historical data available")

            with tab2:
                if historical_data is not None:
                    st.plotly_chart(
                        create_technical_indicators_chart(historical_data, ticker_input),
                        use_container_width=True
                    )
                else:
                    st.warning("No historical data available")

            with tab3:
                if historical_data is not None:
                    st.plotly_chart(
                        create_volume_chart(historical_data, ticker_input),
                        use_container_width=True
                    )
                else:
                    st.warning("No historical data available")

            with tab4:
                st.subheader("🤖 AI Price Prediction")
                st.info("AI prediction feature is under development")

                # 예측 파라미터
                col1, col2 = st.columns(2)
                with col1:
                    model_type = st.selectbox("Model", ["LSTM", "Transformer"])
                with col2:
                    prediction_days = st.slider("Prediction Days", 1, 30, 5)

                if st.button("Generate Prediction"):
                    with st.spinner("Generating predictions..."):
                        # TODO: 실제 모델 예측 구현
                        st.success("Prediction completed!")

                        # 더미 예측 데이터
                        future_dates = pd.date_range(
                            start=datetime.now(),
                            periods=prediction_days,
                            freq='D'
                        )
                        predictions = [price + np.random.uniform(-5, 5) * (i + 1)
                                     for i in range(prediction_days)]

                        # 예측 차트
                        fig = go.Figure()

                        # 과거 데이터
                        if historical_data is not None:
                            recent_data = historical_data.tail(30)
                            fig.add_trace(go.Scatter(
                                x=recent_data['Date'] if 'Date' in recent_data.columns else recent_data.index,
                                y=recent_data['Close'],
                                mode='lines',
                                name='Historical',
                                line=dict(color='blue')
                            ))

                        # 예측 데이터
                        fig.add_trace(go.Scatter(
                            x=future_dates,
                            y=predictions,
                            mode='lines+markers',
                            name='Prediction',
                            line=dict(color='red', dash='dash')
                        ))

                        fig.update_layout(
                            title=f'{ticker_input} Price Prediction ({model_type})',
                            yaxis_title='Price',
                            xaxis_title='Date',
                            height=500,
                            template='plotly_white'
                        )

                        st.plotly_chart(fig, use_container_width=True)

            # 데이터 테이블
            with st.expander("📋 View Raw Data"):
                if historical_data is not None:
                    st.dataframe(historical_data, use_container_width=True)

        else:
            st.error(f"Failed to fetch data for {ticker_input}")

    # 푸터
    st.markdown("---")
    st.markdown(
        """
        <div style='text-align: center; color: gray;'>
        <p>Stock Price Prediction Dashboard v1.0.0</p>
        <p>Data sources: Yahoo Finance, Naver Finance, Alpha Vantage</p>
        </div>
        """,
        unsafe_allow_html=True
    )

    # 자동 새로고침
    if auto_refresh:
        import time
        time.sleep(30)
        st.rerun()


if __name__ == "__main__":
    main()
