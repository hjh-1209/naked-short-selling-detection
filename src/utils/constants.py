"""
[src/utils/constant.py] 논문 명세 전역 미시구조 상수 및 표준 데이터프레임 스키마
"""

FEATURE_DELTA_SI = 'delta_si'          
FEATURE_OFI = 'ofi'                    
FEATURE_PRICE_IMPACT = 'price_impact'  

REQUIRED_COLUMNS = [
    'date', 'ticker', 'close_price', 'volume', 
    'short_volume', 'loan_balance_diff', 'ofi', 'price_impact'
]

EPSILON = 1e-8
RISK_HIGH_THRESHOLD = 0.85
RISK_WARNING_THRESHOLD = 0.60