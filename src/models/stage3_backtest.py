import numpy as np
import pandas as pd
from scipy.stats import genpareto

class Stage3Backtest:
    """
    Stage 3: 극단치 이론(EVT) 기반 동적 임계치 설정 및 백테스트 평가 모듈
    """
    def __init__(self, quantile_cutoff: float = 0.95, extreme_alpha: float = 0.99):
        # quantile_cutoff: 극단치 분포(GPD)를 적용할 기무(Threshold) 기준점 (u)
        # extreme_alpha: 최종 무차입공매도로 확정할 dynamic 극단 신뢰수준
        self.quantile_cutoff = quantile_cutoff
        self.extreme_alpha = extreme_alpha

    def calculate_evt_threshold(self, scores: np.ndarray) -> float:
        """
        극단치 이론(EVT)의 Peaks-Over-Threshold(POT) 방식을 적용하여 동적 임계치 산출
        """
        # 1. 1차 컷오프(u) 설정
        u = np.quantile(scores, self.quantile_cutoff)
        tail_excesses = scores[scores > u] - u
        
        # 꼬리 관측치가 너무 적으면 안정적인 분포 추정이 어려우므로 고정치 방어 로직 적용
        if len(tail_excesses) < 5:
            return np.quantile(scores, self.extreme_alpha)
            
        try:
            # 2. 일반화 파레토 분포(GPD) 모수 추정 (Shape: c, Scale: loc, scale)
            # scipy의 genpareto.fit은 MLE(최대우도추정) 방식으로 매개변수를 산출합니다.
            c, loc, scale = genpareto.fit(tail_excesses, floc=0)
            
            # 3. EVT 기반 극단적 동적 임계치(Value at Risk 프록시) 계산
            n = len(scores)
            N_u = len(tail_excesses)
            
            # POT 공식 반영 수식
            term = (n / N_u) * (1 - self.extreme_alpha)
            if c != 0:
                dynamic_threshold = u + (scale / c) * (重term**(-c) - 1)
            else:
                dynamic_threshold = u - scale * np.log(term)
                
            return float(np.clip(dynamic_threshold, u, 1.0))
            
        except Exception as e:
            # 에러 발생 시 분위수 기반 보수적 임계치 반환
            return float(np.quantile(scores, self.extreme_alpha))

    def run_sliding_window_backtest(self, df: pd.DataFrame, window_size: int = 60) -> pd.DataFrame:
        """
        시간 인식 슬라이딩 윈도우 시뮬레이션
        과거 window_size만큼의 데이터를 보고 당일의 EVT 임계치를 갱신하여 무차입공매도 최종 적발 여부(Flag) 결정
        """
        df = df.copy().sort_values(by='date').reset_index(drop=True)
        df['evt_threshold'] = np.nan
        df['final_detection_flag'] = 0
        
        print(f"[Stage 3] 슬라이딩 윈도우 백테스트 수행 중 (윈도우 크기: {window_size}일)...")
        
        # 슬라이딩 윈도우 루프
        for i in range(window_size, len(df)):
            # 과거 데이터 윈도우 추출
            window_data = df.iloc[i-window_size:i]
            scores_history = window_data['final_ns_score'].values
            
            # 동적 임계치 계산
            threshold = self.calculate_evt_threshold(scores_history)
            df.loc[i, 'evt_threshold'] = threshold
            
            # 당일 점수가 동적 임계치를 넘으면 '최종 무차입공매도 의심 거래'로 flag 지정
            if df.loc[i, 'final_ns_score'] >= threshold:
                df.loc[i, 'final_detection_flag'] = 1
                
        # 앞선 초기 윈도우 구간 결측 처리 보완
        df['evt_threshold'] = df['evt_threshold'].ffill().bfill()
        
        return df

if __name__ == "__main__":
    print("[Stage 3 Model] EVT 및 백테스트 모듈 평가를 시작합니다.")
    
    # 200일 치 가상의 시계열 스코어 파이프라인 데이터 생성
    np.random.seed(42)
    dates = pd.date_range(start="2026-01-01", periods=100).strftime('%Y-%m-%d')
    
    # 대부분은 낮은 위험도를 가짐
    mock_scores = np.random.beta(a=0.5, b=5, size=100)
    
    # 특정 날짜(45번째 날, 85번째 날)에 극단적 리스크 점수 발생 (무차입공매도 포착)
    mock_scores[45] = 0.98
    mock_scores[85] = 0.95
    
    pipeline_df = pd.DataFrame({
        'date': dates,
        'final_ns_score': mock_scores
    })
    
    backtester = Stage3Backtest(quantile_cutoff=0.90, extreme_alpha=0.98)
    results_df = backtester.run_sliding_window_backtest(pipeline_df, window_size=30)
    
    print("\n=== Stage 3 최종 백테스트 탐지 레포트 (적발된 거래 내역) ===")
    detected_cases = results_df[results_df['final_detection_flag'] == 1]
    if not detected_cases.empty:
        print(detected_cases[['date', 'final_ns_score', 'evt_threshold', 'final_detection_flag']])
    else:
        print("동적 임계치를 초과한 무차입공매도 의심 거래가 발견되지 않았습니다.")