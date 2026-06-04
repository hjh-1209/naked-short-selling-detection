import os
import numpy as np
import pandas as pd
import statsmodels.api as sm
from statsmodels.regression.linear_model import OLS

class Stage1Econometric:
    """
    [src/models/stage1_econometric.py]
    Stage 1: 계량경제학 분석 모델 (통계적 현상 규명 및 이중차분법 DID 구조)
    시장 공개 데이터의 유의성을 검정하고, 파이프라인의 1차 기초 스크리닝을 수행합니다.
    """
    def __init__(self):
        self.model = None

    def run_panel_ols(self, df: pd.DataFrame) -> dict:
        """
        공매도 거래량에 영향을 미치는 거시/미시 변수들의 통계적 유의성을 검정하는 OLS 회귀분석
        """
        df = df.copy()
        
        # 종속 변수 (Y): 공매도 거래량
        Y = df['short_volume']
        
        # 독립 변수 (X): 대차잔고 증분, 주문불균형(OFI), 가격충격 + 상수항(Intercept)
        X = df[['loan_balance_diff', 'ofi', 'price_impact']]
        X = sm.add_constant(X)
        
        print("[Stage 1] OLS 패널 회귀분석을 실행합니다...")
        self.model = OLS(Y, X).fit()
        
        # 주요 결과 추출
        results = {
            'summary': self.model.summary().as_text(),
            'pvalues': self.model.pvalues.to_dict(),
            'rsquared': self.model.rsquared,
            'params': self.model.params.to_dict()
        }
        return results

    def estimate_did_effect(self, df: pd.DataFrame) -> dict:
        """
        이중차분법 (Difference-in-Differences, DID) 효과 추정 프록시
        특정 이벤트(예: 공매도 규제 정책 변화 등) 전후의 집단간 정책 효과 분석
        """
        df = df.copy()
        
        # 가상의 DID 변수 생성 (실제 연구 적용을 위한 인프라 구성)
        np.random.seed(42)
        df['treated'] = np.random.choice([0, 1], size=len(df))
        df['after'] = np.random.choice([0, 1], size=len(df))
        
        # 상호작용항 (DID 결정 변수)
        df['did_interaction'] = df['treated'] * df['after']
        
        Y = df['short_volume']
        X = df[['treated', 'after', 'did_interaction']]
        X = sm.add_constant(X)
        
        print("[Stage 1] 이중차분법(DID) 회귀분석을 실행합니다...")
        did_model = OLS(Y, X).fit()
        
        return {
            'summary': did_model.summary().as_text(),
            'did_coefficient': did_model.params.get('did_interaction', 0.0),
            'pvalue': did_model.pvalues.get('did_interaction', 1.0)
        }

    def run_screening_pipeline_proxy(self, df: pd.DataFrame, feature_cols: list) -> pd.DataFrame:
        """
        📌 파이프라인 연동용 가이드 인터페이스:
        계량분석 후 잔차(Residual) 또는 분위수 스케일을 기반으로 1차 의심 거래를 마킹하고
        Isolation Forest 연성 변환용 anomaly_score의 프록시 기반 데이터프레임을 반환합니다.
        """
        res_df = df.copy()
        
        # 임시 OLS 적합을 통한 잔차 스케일 기반 이상치 스코어 동적 추정
        Y = res_df['short_volume']
        X = res_df[feature_cols]
        X = sm.add_constant(X)
        inter_model = OLS(Y, X).fit()
        
        # 잔차가 클수록 결제 예측 불일치성이 크다고 가정 (낮을수록 이상치화 되도록 매핑)
        res_df['anomaly_score'] = -abs(inter_model.resid) / (inter_model.resid.std() + 1e-8)
        
        # 하위 15%의 극단치 영역을 1차 의심군으로 마킹 (contamination=0.15 스케일 매핑)
        thresh = np.quantile(res_df['anomaly_score'], 0.15)
        res_df['stage1_suspect_flag'] = np.where(res_df['anomaly_score'] <= thresh, 1, 0)
        
        return res_df

if __name__ == "__main__":
    print("[Stage 1 Model] 통합 검증 테스트를 시작합니다.")
    
    np.random.seed(42)
    n_samples = 100
    
    mock_pipeline_data = pd.DataFrame({
        'short_volume': np.random.gamma(shape=5, scale=200, size=n_samples),
        'loan_balance_diff': np.random.normal(1000, 300, size=n_samples),
        'ofi': np.random.normal(0, 0.3, size=n_samples),
        'price_impact': np.random.exponential(scale=0.01, size=n_samples)
    })
    
    econometric_model = Stage1Econometric()
    ols_res = econometric_model.run_panel_ols(mock_pipeline_data)
    print(f"\nR-squared (설명력): {ols_res['rsquared']:.4f}")