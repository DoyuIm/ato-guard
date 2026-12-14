"""3단계: 위험도에 따라 통과·추가 인증·차단으로 나눈다."""
from __future__ import annotations

import numpy as np
import pandas as pd

from .features import IMPOSSIBLE_KMH

STEP_UP = 0.97   # 추가 인증(OTP, 이메일 확인)
BLOCK = 0.995    # 차단 + 사용자 알림
SENSITIVE_ACTIONS = {"password_change", "points_redeem", "contact_change"}
SENSITIVE_STEP_UP = 0.85  # 로그인은 통과했어도 민감 행동 직전에 다시 확인
SESSION_STEP_UP = 0.96    # 계정 페이지 진입 시점 점수. 정상 오탐 합계 3% 이내가 되도록 시드 5개로 정함


def decide(df: pd.DataFrame, step_up: float = STEP_UP, block: float = BLOCK,
           sensitive_step_up: float = SENSITIVE_STEP_UP,
           session_step_up: float = SESSION_STEP_UP) -> pd.DataFrame:
    """rule_score, model_score, speed_kmh, action 열이 있는 df에 판정을 붙인다.

    session_score 열이 있으면 계정 페이지 진입 시점의 2차 확인(step_up_session)도 한다.
    login_decision은 2차 확인 전, 로그인 시점만의 판정이다.
    임계값 인자는 기본값이 운영값이고, 임계값 스윕(sweep.py)에서만 바꾼다.
    """
    risk = np.maximum(df["rule_score"], df["model_score"])
    impossible = df["speed_kmh"] > IMPOSSIBLE_KMH
    risk = np.where(impossible, np.maximum(risk, step_up), risk)
    # 데이터센터(클라우드·호스팅) IP 로그인은 사람 사용자에게 드물다. 기기·국가가 익숙해 보여도
    # 최소 추가 인증을 받게 한다. VPN 사용자는 OTP 한 번이 비용이다(합성 데이터 정상 사용자에는 없음).
    if "is_datacenter" in df:
        risk = np.where(df["is_datacenter"] == 1, np.maximum(risk, step_up), risk)
    # 기기 바인딩: 등록된 기기 ID인데 기기 증명이 없거나 틀리면 위조 의심. 최소 추가 인증.
    # 진짜 사용자라도 앱 재설치 등으로 증명을 못 낼 수 있어 바로 막지는 않고 OTP로 확인한다.
    spoof = df["device_unverified"] == 1 if "device_unverified" in df else False
    risk = np.where(spoof, np.maximum(risk, step_up), risk)
    # 모델 점수만으로는 차단하지 않는다. 규칙 근거나 불가능한 이동이 같이 있어야 차단.
    hard_evidence = (df["rule_score"] > 0) | impossible | spoof
    decision = np.select([(risk >= block) & hard_evidence, risk >= step_up],
                         ["block", "step_up"], "allow")
    # 로그인 직후 민감 행동은 문턱을 낮춰 한 번 더 막는다.
    escalate = ((decision == "allow") & df["action"].isin(SENSITIVE_ACTIONS)
                & (risk >= sensitive_step_up))
    decision = np.where(escalate, "step_up_action", decision)
    login_decision = decision
    if "session_score" in df:
        # NaN(계정 페이지 미방문)은 비교 결과가 False라서 2차 확인을 하지 않는다.
        session = (decision == "allow") & (df["session_score"] >= session_step_up)
        decision = np.where(session, "step_up_session", decision)
    return df.assign(risk=risk, login_decision=login_decision, decision=decision)
