# 📈 불법 무차입공매도 3단계 하이브리드 탐지 시스템
> **Naked Short-Selling Detection System using Financial Microstructure & PU-Learning**

금융 미시구조(Financial Microstructure) 데이터와 준지도학습(Semi-Supervised Learning) 알고리즘을 결합하여 주식 시장 내 불법 무차입공매도(Naked Short Selling)를 정밀하게 적발하는 파이프라인 시스템입니다. 데이터 수집부터 통계적 검정, 머신러닝 리스크 스코어링, 동적 임계치 백테스트까지 일련의 과정을 End-to-End로 자동화했습니다.

## ✨ Key Features
- **Data Pipeline**: KRX 오픈 API 연동 및 3대 핵심 미시구조 피처(대차 비정합성, 주문불균형, 가격충격도) 전처리 모듈화
- **Hybrid Detection**: OLS 잔차 회귀 분석(Stage 1) ➔ Isolation Forest 및 nnPU XGBoost(Stage 2) ➔ EVT 동적 임계치 마킹(Stage 3)
- **Robust Architecture**: `Makefile`, `setup.py` 기반의 패키지 관리 및 `pytest` 단위 테스트 체계 구축
- **Transparency & XAI**: 주피터 노트북을 통한 단계별 검증 및 탐지 결과 소명용 리포트(`html`, `json`) 산출

---

## 📁 Repository Architecture

프로젝트는 유지보수성과 확장성을 고려하여 모듈별로 명확히 분리되어 있습니다.

```text
naked-short-selling-detection/
├── docs/                   # 프로젝트 방법론, API 및 피처 엔지니어링 명세서
├── logs/                   # 파이프라인 가동 시스템 텍스트 로그 보관
├── notebooks/              # 단계별 데이터 탐색(EDA), 모델 튜닝 및 결과 시각화 노트북
├── results/                # 파이프라인 연산 최종 결과물 (CSV, JSON, HTML)
├── src/                    # 시스템 코어 패키지 (비즈니스 로직)
│   ├── data/               # 데이터 수집(collector), 전처리(preprocessor), 피처 가공(feature_engineer)
│   ├── models/             # 3단계 핵심 분석 모형 (계량경제, ML, EVT 시뮬레이터)
│   ├── pipeline/           # 스크리닝(batch1) 및 스코어링(batch2) 마스터 제어기
│   ├── utils/              # 전역 상수(constants.py) 및 헬퍼 함수
│   ├── config.py           # 시스템 전역 환경 설정 제어
│   └── logger.py           # 중앙 집중형 로깅 인프라
├── tests/                  # 각 모듈별 무결성 검증을 위한 단위 테스트(Unit Tests)
├── Makefile                # 빌드, 테스트, 실행 자동화 스크립트
├── RESEARCH_DESIGN.md      # 연구 설계 및 알고리즘 아키텍처 상세 문서
├── requirements.txt        # Python 의존성 패키지 명세
└── setup.py                # 로컬 패키지 설치 및 배포 설정
