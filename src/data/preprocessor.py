import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler

class DataPreprocessor:
    """
    수집된 금융 데이터의 결측치 처리, 노이즈 필터링 및 정규화를 담당하는 클래스
    (최신 Pandas 2.x 문법 준수)
    """
    def __init__(self):
        self.scaler = StandardScaler()

    def handle_missing_values(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        주말/공휴일 등으로 인한 결측치나 무한대(inf) 값이 존재할 경우 정제
        """
        df = df.copy()
        # 무한대 값을 NaN으로 변환
        df.replace([np.inf, -np.inf], np.nan, inplace=True)
        
        # 최신 Pandas 문법: fillna(method='ffill') 대신 ffill() 및 bfill() 함수 직접 호출
        df.ffill(inplace=True) # 직전 데이터로 채우기
        df.bfill(inplace=True) # 첫 행 결측치 대비 다음 데이터로 채우기
        return df

    def filter_noise_moving_average(self, df: pd.DataFrame, window: int = 5) -> pd.DataFrame:
        """
        단기 노이즈를 줄이기 위해 주요 변수들의 이동평균(Smooth 변수)을 생성
        """
        df = df.copy()
        df['short_vol_ma'] = df['short_volume'].rolling(window=window, min_periods=1).mean()
        df['ofi_ma'] = df['ofi'].rolling(window=window, min_periods=1).mean()
        return df

    def scale_features(self, df: pd.DataFrame, feature_cols: list) -> tuple:
        """
        머신러닝 모델(Stage 2)의 안정적인 학습을 위해 수치형 변수들을 표준화(Z-score)
        """
        df = df.copy()
        scaled_features = self.scaler.fit_transform(df[feature_cols])
        
        # 스케일링된 변수들을 새로운 컬럼명으로 추가
        for i, col in enumerate(feature_cols):
            df[f'scaled_{col}'] = scaled_features[:, i]
            
        return df, self.scaler

if __name__ == "__main__":
    print("[Preprocessor] 테스트를 시작합니다.")
    
    # 가상의 데이터프레임 생성
    mock_data = pd.DataFrame({
        'date': ['2026-06-01', '2026-06-02', '2026-06-03'],
        'short_volume': [1000, 1500, np.inf], # 테스트용 무한대 배치
        'ofi': [-0.2, 0.5, 0.1],
        'price_impact': [0.001, 0.002, 0.0015]
    })
    
    preprocessor = DataPreprocessor()
    clean_df = preprocessor.handle_missing_values(mock_data)
    clean_df = preprocessor.filter_noise_moving_average(clean_df, window=2)
    
    features = ['short_volume', 'ofi', 'price_impact']
    final_df, _ = preprocessor.scale_features(clean_df, features)
    
    print("\n[전처리 완료 샘플]")
    print(final_df[['date', 'short_volume', 'scaled_short_volume', 'ofi_ma']])