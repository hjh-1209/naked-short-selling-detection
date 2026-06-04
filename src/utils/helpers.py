import os
import numpy as np
import pandas as pd
import shap
from xgboost import XGBClassifier

class ExplanationGenerator:
    """
    적발된 무차입공매도 의심 거래에 대해 변수별 기여도(SHAP)를 산출하여 
    규제기관 소명용 데이터를 생성하는 유틸리티 클래스
    """
    def __init__(self, trained_xgb_model: XGBClassifier, feature_cols: list):
        self.model = trained_xgb_model
        self.feature_cols = feature_cols
        # TreeExplainer를 사용하여 XGBoost 모델의 SHAP 트리 생성기 가동
        self.explainer = shap.TreeExplainer(self.model)

    def generate_regulatory_report(self, target_row: pd.DataFrame) -> dict:
        """
        특정 적발 거래일(1개 행) 데이터를 받아 변수별 정량적 기여도 보고서 데이터 생성
        """
        X_input = target_row[self.feature_cols]
        
        # SHAP 값 계산 (각 변수가 확률에 미친 영향력 벡터 산출)
        shap_values = self.explainer.shap_values(X_input)
        
        # 이진 분류 모델의 경우 1번 클래스(Positive) 기여도 추출
        if isinstance(shap_values, list):
            shap_vec = shap_values[1][0]
        else:
            shap_vec = shap_values[0] if len(shap_values.shape) > 1 else shap_values

        # 기여도 절댓값의 총합 대비 비율 계산 (정량적 소명 비율 %화)
        abs_shap = np.abs(shap_vec)
        total_impact = np.sum(abs_shap) + 1e-8
        contributions = (abs_shap / total_impact) * 100

        # 결과 딕셔너리 빌드
        report = {
            'date': str(target_row['date'].values[0]),
            'ticker': str(target_row['ticker'].values[0]),
            'risk_score': float(target_row['final_ns_score'].values[0]),
            'details': {}
        }

        for i, col in enumerate(self.feature_cols):
            report['details'][col] = {
                'raw_value': float(X_input[col].values[0]),
                'shap_value': float(shap_vec[i]),
                'contribution_pct': float(contributions[i])
            }
            
        return report

    def print_formatted_report(self, report: dict):
        """
        생성된 소명 레포트를 규제기관 양식 형태로 터미널에 깔끔하게 출력
        """
        print("\n" + "="*60)
        print(f"📋 [규제기관 소명 자료] 무차입공매도 적발 원인 분석 보고서")
        print("="*60)
        print(f"■ 대상 종목  : {report['ticker']}")
        print(f"■ 탐지 일단  : {report['date']}")
        print(f"■ 위험도 점수: {report['risk_score']:.4f} (동적 임계치 초과)")
        print("-"*60)
        print(f"{'변수명 (Feature)':<25} | {'실제값 (Value)':<12} | {'소명 기여도 (Contribution)'}")
        print("-"*60)
        
        # 기여도가 높은 변수 순으로 정렬하여 출력
        sorted_details = sorted(report['details'].items(), key=lambda x: x[1]['contribution_pct'], reverse=True)
        
        for var, data in sorted_details:
            direction = "🔺 위험증가" if data['shap_value'] > 0 else "🔻 위험감소"
            print(f"{var:<25} | {data['raw_value']:<12.4f} | {data['contribution_pct']:>6.1f}% ({direction})")
        print("="*60 + "\n")

if __name__ == "__main__":
    print("[Helpers] SHAP 설명력 모델 단독 테스트를 시작합니다.")
    
    # 가상의 학습 및 데이터 세팅
    np.random.seed(42)
    features = ['delta_si', 'ofi', 'price_impact']
    
    X_train = pd.DataFrame(np.random.normal(0, 1, size=(100, 3)), columns=features)
    y_train = np.random.choice([0, 1], size=100)
    
    mock_xgb = XGBClassifier(n_estimators=10, max_depth=3, random_state=42)
    mock_xgb.fit(X_train, y_train)
    
    # 테스트용 의심 거래일 데이터
    anomaly_sample = pd.DataFrame({
        'date': ['2026-04-07'],
        'ticker': ['005930'],
        'delta_si': [4.2],
        'ofi': [-0.95],
        'price_impact': [0.07],
        'final_ns_score': [0.99]
    })
    
    gen = ExplanationGenerator(mock_xgb, features)
    rep = gen.generate_regulatory_report(anomaly_sample)
    gen.print_formatted_report(rep)