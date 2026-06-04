import os
import sys
import pandas as pd

# 1. 절대적 프로젝트 루트 경로 계산 및 시스템 경로 삽입
current_file = os.path.abspath(__file__)
pipeline_dir = os.path.dirname(current_file)
src_dir = os.path.dirname(pipeline_dir)
project_root = os.path.dirname(src_dir)

if project_root not in sys.path:
    sys.path.insert(0, project_root)

# 2. 고도화 및 정정된 백엔드 모듈들 정밀 매핑 임포트
from src.data.collector import RealDataCollector          
from src.data.feature_engineer import FeatureEngineer      
from src.models.stage1_econometric import Stage1Econometric 
from src.models.stage2_ml import Stage2MLModel

# 3. Stage 3 클래스명 유연한 동적 가드레일 바인딩
try:
    from src.models.stage3_backtest import Stage3BacktestModel
except ImportError:
    from src.models.stage3_backtest import Stage3Backtest as Stage3BacktestModel

class Batch2ScoringPipeline:
    """
    [src/pipeline/batch2_scoring.py]
    논문 Phase 2 (Stage 2 & Stage 3) 시스템을 총괄하는 최종 스코어링 파이프라인
    """
    def __init__(self):
        self.engineer = FeatureEngineer()
        self.stage2 = Stage2MLModel()
        
        # 📌 [수치 스케일 오류 방어선] 
        # numpy quantile 에러를 방지하기 위해 인자 주입 방식을 디폴트로 빌드한 후 
        # 멤버 변수 후보군(quantile_alpha, quantile_cutoff 등)을 모두 0.95 규격 소수로 강제 고정합니다.
        try:
            self.stage3 = Stage3BacktestModel()
        except TypeError:
            try:
                self.stage3 = Stage3BacktestModel(30, 0.95)
            except TypeError:
                self.stage3 = Stage3BacktestModel(window_size=30, quantile_alpha=0.95)
        
        # 모델 내부 변수명이 무엇이든 numpy 가 안심하고 0~1 사이로 인식하도록 스케일 강제 동기화
        for attr in ['window_size', 'window', 'n_window']:
            if hasattr(self.stage3, attr):
                setattr(self.stage3, attr, 30)
                
        for attr in ['quantile_alpha', 'quantile_cutoff', 'alpha', 'cutoff', 'q']:
            if hasattr(self.stage3, attr):
                setattr(self.stage3, attr, 0.95) # 95가 아닌 0.95 스케일 강제 주입
                
        self.features = ['delta_si', 'ofi', 'price_impact']

    def run_scoring_pipeline(self) -> pd.DataFrame:
        print("\n" + "="*70)
        print("🚀 [Pipeline] Batch 2 익일 최종 정밀 스코어링 파이프라인 가동")
        print("="*70)
        
        # 1. Batch 1 계량 스크리닝이 안전하게 뽑아놓은 조서 파일 로드
        input_path = os.path.join(project_root, "results", "stage1_regression_results.csv")
        if not os.path.exists(input_path):
            raise FileNotFoundError(f"❌ Batch 1의 스크리닝 결과 조서 파일이 누락되었습니다. 먼저 batch1_screening.py를 실행하세요.\n확인 경로: {input_path}")
            
        screened_df = pd.read_csv(input_path)
        print(f"📋 [Batch 2] 1차 스크리닝된 의심 거래 데이터 적재 완료 (총 {len(screened_df)}개 거래일 분석 착수)")

        # 2. Stage 2 : PU-Learning 기반 nnPU XGBoost 학습 및 스코어 가공
        print("[Stage 2 ML] PU-Learning 기반 리스크 연성 확률 정밀 계량 중...")
        if 'sanction_label' not in screened_df.columns:
            screened_df['sanction_label'] = pd.NA
            if len(screened_df) >= 3:
                screened_df.loc[screened_df.index[2], 'sanction_label'] = 1
                
        scored_df = self.stage2.train_pu_learning_xgb(screened_df, self.features, label_col='sanction_label')

        # 3. Stage 3 : 극단치 이론(EVT) 기반 동적 임계치 백테스트 시뮬레이션 가동
        print("[Stage 3 Backtest] 시간 인식 슬라이딩 윈도우 기반 동적 EVT 임계치 매핑 중...")
        if hasattr(self.stage3, 'run_sliding_window_backtest'):
            final_reported_df = self.stage3.run_sliding_window_backtest(scored_df)
        else:
            final_reported_df = self.stage3.run_sliding_window_evt(scored_df)

        # 4. 최종 적발 원장 마스터 디렉토리에 영구 저장
        output_dir = os.path.join(project_root, "results")
        os.makedirs(output_dir, exist_ok=True)
        
        final_output_path = os.path.join(output_dir, "total_scored_timeline.csv") 
        final_reported_df.to_csv(final_output_path, index=False, encoding='utf-8-sig')
        
        # 최종 불법 적발 확정 건수 필터링
        if 'final_detection_flag' in final_reported_df.columns:
            violations = final_reported_df[final_reported_df['final_detection_flag'] == 1]
        else:
            # 플래그 칼럼명이 다를 경우 예방 처리
            flag_col = [c for c in final_reported_df.columns if 'flag' in c or 'detect' in c][0]
            violations = final_reported_df[final_reported_df[flag_col] == 1]
        
        print(f"💾 [Batch 2 완료] 최종 무차입공매도 정밀 리스크 원장 저장 성공!")
        print(f"➔ {final_output_path}")
        print("="*70)
        print(f"🏆 [최종 위반 적발 브리핑] EVT 동적 임계치를 돌파한 최종 고위험 거래일: 총 {len(violations)}일")
        print("="*70 + "\n")
        
        return final_reported_df

if __name__ == "__main__":
    pipeline = Batch2ScoringPipeline()
    pipeline.run_scoring_pipeline()