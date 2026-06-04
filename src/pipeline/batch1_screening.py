import os
import sys
import importlib.util
import pandas as pd

# 📌 1. 절대적 프로젝트 루트 경로 계산
current_file = os.path.abspath(__file__) # batch1_screening.py 위치
pipeline_dir = os.path.dirname(current_file) # pipeline/ 폴더 위치
src_dir = os.path.dirname(pipeline_dir) # src/ 폴더 위치
project_root = os.path.dirname(src_dir) # naked-short-selling-detection/ 루트 위치

if project_root not in sys.path:
    sys.path.insert(0, project_root)

# 📌 2. 경로 인식 꼬임 방지를 위해 feature_engineer.py 파일의 물리적 경로 직접 타겟팅 (동적 로드)
target_engineer_path = os.path.join(src_dir, "data", "feature_engineer.py")

if not os.path.exists(target_engineer_path):
    raise FileNotFoundError(f"❌ 정확한 위치에 feature_engineer.py 파일이 없습니다. 확인된 경로:\n➔ {target_engineer_path}")

# 파일을 물리적으로 직접 읽어 클래스 컴파일 바인딩
spec = importlib.util.spec_from_file_location("feature_engineer_module", target_engineer_path)
fe_module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(fe_module)
FeatureEngineer = fe_module.FeatureEngineer # 🎯 우리가 채워 넣은 진짜 FeatureEngineer 클래스 추출 성공

# 📌 3. 나머지 정상 모듈 임포트
from src.data.collector import RealDataCollector
from src.models.stage1_econometric import Stage1Econometric


class Batch1IntradayScreeningPipeline:
    """
    [src/pipeline/batch1_screening.py]
    논문 Phase 1 및 Stage 1 계량경제학 스크리닝을 집행하는 전방 파이프라인
    """
    def __init__(self):
        self.collector = RealDataCollector()
        self.engineer = FeatureEngineer()  # 동적으로 직접 로드된 최신 무결성 객체 적재
        self.screener = Stage1Econometric() 
        self.features = ['delta_si', 'ofi', 'price_impact']

    def run_pipeline(self, ticker: str, start_date: str, end_date: str) -> pd.DataFrame:
        print("\n" + "="*70)
        print(f"🚀 [Pipeline] Batch 1 장중 고위험 계량 스크리닝 파이프라인 가동 ({ticker})")
        print("="*70)
        
        # 1. 실제 KRX 주가 데이터 및 API 가두리 가동
        raw_df = self.collector.integrate_real_pipeline(ticker, start_date, end_date)
        if raw_df.empty:
            print("❌ [Batch 1] 데이터 수집 실패로 파이프라인을 종료합니다.")
            return pd.DataFrame()
            
        # 2. 전처리 및 시계열 결측치 처리 
        clean_df = self.engineer.handle_missing_values(raw_df)
        smoothed_df = self.engineer.filter_noise_moving_average(clean_df, window=5)
        feature_df = self.engineer.construct_features(smoothed_df)
        
        # 3. 오리지널 논문 소스코드에 내장된 계량 OLS 유의성 진단 단독 가동
        self.screener.run_panel_ols(feature_df)
        
        # 4. 파이프라인 전용 프록시 스크리닝 시퀀스 가동
        screened_df = self.screener.run_screening_pipeline_proxy(feature_df, self.features)
        
        # 5. 후방 batch2_scoring.py 가 읽어갈 수 있도록 결과물 로컬 디스크에 영구 마킹
        output_dir = os.path.join(project_root, "results")
        os.makedirs(output_dir, exist_ok=True)
        
        output_path = os.path.join(output_dir, "stage1_regression_results.csv")
        screened_df.to_csv(output_path, index=False, encoding='utf-8-sig')
        
        print(f"💾 [Batch 1 완료] 계량 회귀 스크리닝 조서 파일 저장 성공:\n➔ {output_path}")
        print("="*70 + "\n")
        
        return screened_df

if __name__ == "__main__":
    pipeline = Batch1IntradayScreeningPipeline()
    result_df = pipeline.run_pipeline("005930", "2026-02-04", "2026-06-04")
    
    print("=== [계량 스크리닝 아웃풋 생성 검증 완료] ===")
    suspects = result_df[result_df['stage1_suspect_flag'] == 1]
    print(f"■ OLS 잔차 임계 이탈로 필터링된 의심 거래일 수: {len(suspects)}일")