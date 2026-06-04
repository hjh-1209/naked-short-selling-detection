import os
import logging
from logging.handlers import RotatingFileHandler

CURRENT_FILE = os.path.abspath(__file__)
SRC_DIR = os.path.dirname(CURRENT_FILE)
PROJECT_ROOT = os.path.dirname(SRC_DIR)

def setup_pipeline_logger(name: str = "NakedShortDetection") -> logging.Logger:
    """
    [src/logger.py] 중앙 파이프라인 실시간 모니터링 로깅 인프라
    """
    log_dir_path = os.path.join(PROJECT_ROOT, "logs")
    os.makedirs(log_dir_path, exist_ok=True)
    log_file_path = os.path.join(log_dir_path, "pipeline.log")
    
    logger = logging.getLogger(name)
    logger.setLevel(logging.INFO)
    
    if not logger.handlers:
        file_handler = RotatingFileHandler(log_file_path, maxBytes=5*1024*1024, backupCount=3, encoding='utf-8')
        file_formatter = logging.Formatter('[%(asctime)s] [%(levelname)s] [%(filename)s:%(lineno)d]: %(message)s', datefmt='%Y-%m-%d %H:%M:%S')
        file_handler.setFormatter(file_formatter)
        
        stream_handler = logging.StreamHandler()
        stream_formatter = logging.Formatter('[%(levelname)s] %(message)s')
        stream_handler.setFormatter(stream_formatter)
        
        logger.addHandler(file_handler)
        logger.addHandler(stream_handler)
        
    return logger

pipeline_logger = setup_pipeline_logger()