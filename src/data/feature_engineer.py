import os
import numpy as np
import pandas as pd

class FeatureEngineer:
    """
    [src/data/feature_engineer.py]
    논문 명세에 맞추어 시장 공개 데이터(주가, 거래량, 공매도량, 대차잔고 등)를 결합하고
    무차입공매도 탐지에 필요한 핵심 3대 미시구조 및 정합성 파생변수를 가공하는 클래스
    """
    def __init__(self, feature_cols: list = None):
        if feature_cols is None:
            self.feature_cols = ['delta_si', 'ofi', 'price_impact']
        else:
            self.feature_cols = feature_cols

    def handle_missing_values(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        1. 금융 시계열 데이터의 결측치 및 비정상 데이터 마스킹/보정 처리
        """
        cleaned_df = df.copy()
        # 가격이나 거래량이 0 이하인 노이즈 데이터 방어 제거
        cleaned_df = cleaned_df[cleaned_df['close_price'] > 0]
        cleaned_df = cleaned_df[cleaned_df['volume'] >= 0]
        
        # 시계열 순서 정렬 및 날짜인식 변환
        cleaned_df['date'] = pd.to_datetime(cleaned_df['date'])
        cleaned_df = cleaned_df.sort_values(by='date').reset_index(drop=True)
        
        # 수치형 변수 내 결측치를 선형 보간(Linear Interpolation) 후 직전 값 채우기(FFill)
        num_cols = ['close_price', 'volume', 'short_volume', 'loan_balance_diff', 'ofi', 'price_impact']
        for col in num_cols:
            if col in cleaned_df.columns:
                cleaned_df[col] = pd.to_numeric(cleaned_df[col], errors='coerce')
                cleaned_df[col] = cleaned_df[col].interpolate(method='linear').ffill().bfill()
                
        return cleaned_df

    def filter_noise_moving_average(self, df: pd.DataFrame, window: int = 5) -> pd.DataFrame:
        """
        2. 금융 미시구조 변수의 고빈도 노이즈 제거를 위한 단기 이동평균(MA) 필터링
        """
        smoothed_df = df.copy()
        if 'ofi' in smoothed_df.columns:
            smoothed_df['ofi'] = smoothed_df['ofi'].rolling(window=window, min_periods=1).mean()
        if 'price_impact' in smoothed_df.columns:
            smoothed_df['price_impact'] = smoothed_df['price_impact'].rolling(window=window, min_periods=1).mean()
            
        return smoothed_df

    def construct_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        3. 논문 수식 및 아키텍처 명세에 따른 최종 3대 피처 확정 및 데이터셋 구성
        """
        feature_df = df.copy()
        
        if 'loan_balance_diff' in feature_df.columns and 'short_volume' in feature_df.columns:
            raw_delta = (feature_df['loan_balance_diff'] - feature_df['short_volume']) / (feature_df['short_volume'] + 1e-8)
            feature_df['delta_si'] = np.clip(raw_delta, -5.0, 5.0)
        else:
            feature_df['delta_si'] = 0.0

        if pd.api.types.is_datetime64_any_dtype(feature_df['date']):
            feature_df['date'] = feature_df['date'].dt.strftime('%Y-%m-%d')

        core_cols = ['date', 'ticker', 'close_price', 'volume', 'short_volume', 'loan_balance_diff', 'ofi', 'price_impact', 'delta_si']
        return feature_df[core_cols]

if __name__ == "__main__":
    print("⚙️ [feature_engineer.py] 정상 컴파일 확인용 로컬 블록 작동.")