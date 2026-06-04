import os
import sys

# 프로젝트 최상단 루트 경로 강제 바인딩 (경로 인식 꼬임 원천 차단)
CURRENT_FILE = os.path.abspath(__file__)
SRC_DIR = os.path.dirname(CURRENT_FILE)
PROJECT_ROOT = os.path.dirname(SRC_DIR)

if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from .config import ProjectConfig
from .logger import pipeline_logger