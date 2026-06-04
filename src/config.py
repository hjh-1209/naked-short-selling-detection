import os

CURRENT_FILE = os.path.abspath(__file__)
SRC_DIR = os.path.dirname(CURRENT_FILE)
PROJECT_ROOT = os.path.dirname(SRC_DIR)

class ProjectConfig:
    """
    [src/config.py] 무차입공매도 탐지 프로젝트 전역 환경 설정 제어 엔진
    """
    ROOT_DIR = PROJECT_ROOT
    SRC_DIR = SRC_DIR
    DATA_DIR = os.path.join(PROJECT_ROOT, "data")
    RESULTS_DIR = os.path.join(PROJECT_ROOT, "results")
    LOG_DIR = os.path.join(PROJECT_ROOT, "logs")
    
    DEFAULT_TICKER = "005930"
    DEFAULT_START_DATE = "2026-02-04"
    DEFAULT_END_DATE = "2026-06-04"
    
    STAGE1_CONTAMINATION = 0.15
    STAGE2_ESTIMATORS = 100
    STAGE2_LEARNING_RATE = 0.05
    STAGE3_WINDOW_SIZE = 30
    STAGE3_QUANTILE_ALPHA = 0.95

    @classmethod
    def initialize_directories(cls):
        """가동에 필요한 물리 하드디스크 폴더 자동 생성"""
        for directory in [cls.DATA_DIR, cls.RESULTS_DIR, cls.LOG_DIR]:
            os.makedirs(directory, exist_ok=True)