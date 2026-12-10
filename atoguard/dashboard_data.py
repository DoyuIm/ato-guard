"""대시보드가 보여 줄 표를 만든다. Streamlit 없이 테스트할 수 있게 화면 코드와 나눴다."""
from __future__ import annotations

import numpy as np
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


# ---- 회원가입 ----
SIGNUP_KO = {"allow": "통과", "verify": "추가 인증", "block": "차단"}
SIGNUP_ATTACK_KO = {"normal": "정상", "bot": "봇", "farm": "작업장"}


def signup_breakdown(df: pd.DataFrame) -> pd.DataFrame:
    """뒤 30일 공격 유형별로 가입 시점에 막은 비율과 포인트 보류까지 포함해 막은 비율."""
    t = df[df.ts >= SPLIT]
    stopped = (t.decision != "allow") | t.reward_hold
    kinds = [("봇, 쉬운 캠페인", (t.attack_type == "bot") & ~t.hard),
             ("봇, 어려운 캠페인", (t.attack_type == "bot") & t.hard),
             ("작업장, 휴대폰 돌려 쓰기", (t.attack_type == "farm") & ~t.hard),
             ("작업장, 에뮬레이터", (t.attack_type == "farm") & t.hard)]
    return pd.DataFrame([{"유형": name, "건수": int(m.sum()),
                          "가입 시점에 막음": (t.decision[m] != "allow").mean() if m.any() else float("nan"),
                          "포인트 보류 포함": stopped[m].mean() if m.any() else float("nan")}
                         for name, m in kinds]).set_index("유형")


def signup_review(df: pd.DataFrame) -> pd.DataFrame:
    """뒤 30일 가입 중 추가 인증·차단·포인트 보류된 것을 위험도 높은 순으로."""
    from .signup.service import explain
    t = df[(df.ts >= SPLIT) & ((df.decision != "allow") | df.reward_hold)]
    t = t.sort_values(["risk", "ts"], ascending=[False, True])
    return pd.DataFrame({
        "시각": t.ts, "판정": t.decision.map(SIGNUP_KO), "포인트 보류": t.reward_hold,
        "위험도": t.risk.round(4), "메일": t.email, "IP 종류": t.ip_type,
        "정답(합성)": t.attack_type.map(SIGNUP_ATTACK_KO),
        "근거": [explain(r.decision, r.risk, [h for h in r.rule_hits.split(",") if h]).split(": ", 1)[-1]
               for r in t.itertuples()],
    }, index=t.index)


def signup_presets(df: pd.DataFrame) -> dict[str, dict]:
    """가입 체험 예시. 시각은 앞 30일 마지막 가입 1시간 뒤로 고정해 결과가 매번 같게 한다."""
    ts = df[df.ts < SPLIT].ts.max() + pd.Timedelta(hours=1)
    base = dict(ip_type="mobile", country="KR", referral_code="", ts=ts)
    return {
        "정상 가입": base | dict(email="parkjiwoo88@naver.com", ip="223.41.7.19", device_id="phone_new_1",
                             form_secs=38.0, input_events=31),
        "쉬운 봇": base | dict(email="kimminsu4821@mailinator.com", ip="45.10.20.30", ip_type="datacenter",
                            device_id="bot_x", form_secs=2.0, input_events=1),
        "어려운 봇 한 건": base | dict(email="leeseoyeon91@gmail.com", ip="211.88.3.40",
                                 ip_type="residential", device_id="hb_1", form_secs=28.0, input_events=22),
        # 중간 규칙(데이터센터 IP)만 걸려 가입은 통과하지만, 가입 직후 포인트를 쓰면 지급을 보류한다
        "데이터센터 IP": base | dict(email="choiyuna77@gmail.com", ip="45.77.1.2", ip_type="datacenter",
                                device_id="pc_9", form_secs=30.0, input_events=25),
    }


def hard_bot_campaign(scorer, start: pd.Timestamp, n: int = 40, minutes: float = 60.0,
                      seed: int = 0) -> pd.DataFrame:
    """어려운 봇 n건을 minutes분 동안 몰아 넣고 건마다 판정을 돌려준다(scorer는 사본을 넘길 것).

    한 건씩 보면 사람과 구분되지 않지만, 사이트 전체 가입이 시간당 기준을 넘는 순간부터 추가 인증이 걸린다.
    """
    from .signup.generate import MAIL, MAIL_P, _human_local  # 생성기의 어려운 봇과 같은 메일 모양
    rng = np.random.default_rng(seed)
    rows = []
    for k in range(n):
        ts = start + pd.Timedelta(minutes=minutes * k / n)
        v = scorer.signup(dict(
            email=f"{_human_local(rng)}@{rng.choice(MAIL, p=MAIL_P)}",
            ip=f"{rng.choice([211, 223])}.{rng.integers(0, 256)}.{rng.integers(0, 256)}.{rng.integers(1, 255)}",
            ip_type="residential", country="KR", device_id=f"hb_demo_{k}",
            form_secs=float(rng.uniform(15, 60)), input_events=int(rng.integers(12, 45)),
            referral_code="", ts=ts))
        rows.append({"순서": k + 1, "시각": ts, "판정": SIGNUP_KO[v["decision"]],
                     "위험도": round(v["risk"], 4), "걸린 규칙": ", ".join(v["rule_hits"]) or "-"})
    return pd.DataFrame(rows)
