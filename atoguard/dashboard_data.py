"""대시보드가 보여 줄 표를 만든다. Streamlit 없이 테스트할 수 있게 화면 코드와 나눴다."""
from __future__ import annotations

import pandas as pd

from .pipeline import SPLIT
from .summarize import template_summary

DECISION_KO = {"allow": "통과", "step_up": "추가 인증", "step_up_action": "민감 행동 전 인증",
               "step_up_session": "세션 2차 인증", "block": "차단"}
ATTACK_KO = {"normal": "정상", "stuffing": "크리덴셜 스터핑", "ato": "표적 탈취"}


def shadow(df: pd.DataFrame) -> pd.DataFrame:
    """섀도 모드 기간(뒤 30일)."""
    return df[df.ts >= SPLIT]


def daily_alerts(df: pd.DataFrame) -> pd.DataFrame:
    """섀도 기간 성공 로그인 중 통과가 아닌 판정의 일별 건수. 정상·공격을 나눈다(운영 부하 확인용)."""
    t = shadow(df)
    t = t[t.success & (t.decision != "allow")]
    out = (t.assign(day=t.ts.dt.floor("D"), who=t.label.map({0: "정상", 1: "공격"}),
                    판정=t.decision.map(DECISION_KO))
           .groupby(["day", "who", "판정"]).size().rename("건수").reset_index())
    return out


def attack_breakdown(df: pd.DataFrame) -> pd.DataFrame:
    """공격 유형별로 로그인에 성공한 공격 중 몇 건을 어떤 판정으로 막았는지."""
    t = shadow(df)
    a = t[t.success & (t.label == 1)]
    out = pd.crosstab(a.attack_type.map(ATTACK_KO), a.decision.map(DECISION_KO))
    out["합계"] = out.sum(axis=1)
    out.index.name, out.columns.name = "유형", None
    return out


def review_queue(df: pd.DataFrame, decisions: list[str] | None = None,
                 success_only: bool = True) -> pd.DataFrame:
    """운영자 검토 큐: 통과가 아닌 이벤트를 위험도 높은 순으로. 요약 문장을 붙인다."""
    t = shadow(df)
    t = t[t.decision != "allow"]
    if success_only:
        t = t[t.success]
    if decisions:
        t = t[t.decision.isin(decisions)]
    t = t.sort_values(["risk", "ts"], ascending=[False, True])
    return pd.DataFrame({
        "시각": t.ts, "계정": t.user_id, "판정": t.decision.map(DECISION_KO),
        "위험도": t.risk.round(3), "국가": t.country, "도시": t.city, "IP 종류": t.ip_type,
        "정답(합성)": t.attack_type.map(ATTACK_KO),
        "근거": [template_summary(r).split(": ", 1)[-1] for r in t.itertuples()],
    }, index=t.index)


def missed_attacks(df: pd.DataFrame) -> pd.DataFrame:
    """로그인에 성공했는데 끝까지 통과한 공격. 점수가 임계값에 얼마나 못 미쳤는지 함께 본다."""
    t = shadow(df)
    m = t[t.success & (t.label == 1) & (t.decision == "allow")]
    return pd.DataFrame({
        "시각": m.ts, "계정": m.user_id, "유형": m.attack_type.map(ATTACK_KO),
        "로그인 위험도": m.risk.round(3), "세션 점수": m.session_score.round(3),
        "새 기기": m.new_device, "국가": m.country, "도시": m.city,
        "계정 페이지까지": m.pages_before_account.map(lambda v: "-" if pd.isna(v) else f"{v:.0f}페이지")
        + m.secs_to_account.map(lambda v: "" if pd.isna(v) else f"·{v:.0f}초"),
    }, index=m.index)
