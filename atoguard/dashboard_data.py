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
        "위험도": t.risk.round(4), "국가": t.country, "도시": t.city, "IP 종류": t.ip_type,
        "정답(합성)": t.attack_type.map(ATTACK_KO),
        "근거": [template_summary(r).split(": ", 1)[-1] for r in t.itertuples()],
    }, index=t.index)


def missed_attacks(df: pd.DataFrame) -> pd.DataFrame:
    """로그인에 성공했는데 끝까지 통과한 공격. 점수가 임계값에 얼마나 못 미쳤는지 함께 본다."""
    t = shadow(df)
    m = t[t.success & (t.label == 1) & (t.decision == "allow")]
    return pd.DataFrame({
        "시각": m.ts, "계정": m.user_id, "유형": m.attack_type.map(ATTACK_KO),
        "로그인 위험도": m.risk.round(4), "세션 점수": m.session_score.round(4),
        "새 기기": m.new_device, "국가": m.country, "도시": m.city,
        "계정 페이지까지": m.pages_before_account.map(lambda v: "-" if pd.isna(v) else f"{v:.0f}페이지")
        + m.secs_to_account.map(lambda v: "" if pd.isna(v) else f"·{v:.0f}초"),
    }, index=m.index)


def demo_presets(df: pd.DataFrame, user_id: str = "u0001") -> dict[str, dict]:
    """실시간 체험 예시. '평소 로그인'은 이 사용자의 앞 30일 기록에서 가장 흔한 도시·IP·기기로 만든다.

    시드마다 사용자의 평소 모습이 다르므로 고정값을 쓰면 '평소'가 평소가 아니게 된다.
    체험은 앞 30일로 준비한 채점기에 넣으므로 '평소'도 앞 30일 기록으로 정한다.
    """
    past = df[(df.ts < SPLIT) & (df.user_id == user_id) & df.success & (df.label == 0)]
    keys = ["city", "ip", "device_id", "ua", "ip_type", "country"]
    top = past.groupby(keys).size().idxmax()
    row = past.set_index(keys).loc[top].iloc[0]
    # 시각은 마지막 기록 하루 뒤 같은 시각으로 고정한다. 현재 시각을 쓰면 체험 결과가 시간대에 따라 바뀐다.
    usual = dict(zip(keys, top)) | dict(user_id=user_id, lat=float(row.lat), lon=float(row.lon),
                                        ts=past.ts.max() + pd.Timedelta(days=1))
    return {
        "평소 로그인": usual,
        "해외 데이터센터": usual | dict(ip="45.1.2.3", ip_type="datacenter", country="RU",
                                  city="Moscow", lat=55.75, lon=37.62, device_id="atk_demo", ua="pc"),
        # 공격자가 피해자의 기기 ID를 위조하고 같은 도시의 다른 IP로 들어온 경우
        "같은 도시 + 위조 기기": usual | dict(ip="223.99.1.2"),
    }


def usual_session(df: pd.DataFrame, user_id: str = "u0001") -> tuple[int, float]:
    """이 사용자가 앞 30일 동안 계정 페이지까지 본 페이지 수·걸린 초의 중앙값."""
    past = df[(df.ts < SPLIT) & (df.user_id == user_id) & df.success & (df.label == 0)
              & df.visited_account]
    return int(past.pages_before_account.median()), float(round(past.secs_to_account.median()))
