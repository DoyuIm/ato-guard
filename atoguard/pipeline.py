"""생성 → 규칙 → 특징 → 모델 → 판정 → 섀도 모드 평가까지 한 번에 돌린다.

    python -m atoguard.pipeline
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

from . import risk as R
from .features import FEATURES, SESSION_FEATURES, build_features, build_session_features
from .generate import DAYS, START, generate
from .model import AnomalyModel
from .rules import apply_rules
from .summarize import llm_summary, provider_label

SPLIT = START + pd.Timedelta(days=DAYS // 2)  # 앞 30일 학습, 뒤 30일 섀도 모드


def fit_models(train: pd.DataFrame, seed: int = 7) -> tuple[AnomalyModel, AnomalyModel]:
    """성공한 로그인(라벨은 쓰지 않음)으로 로그인 모델과 세션 모델을 학습한다.

    세션 모델: 계정 페이지 진입 시점에는 로그인 특징과 세션 특징을 둘 다 안다.
    계정 페이지에 들어간 세션만으로 따로 학습한다.
    """
    login_model = AnomalyModel(seed).fit(train)
    session_model = AnomalyModel(seed, FEATURES + SESSION_FEATURES).fit(train[train.visited_account])
    return login_model, session_model


def run(n_users: int = 500, seed: int = 7, nav_habit: bool = True) -> pd.DataFrame:
    df, bad_ips = generate(n_users, seed, nav_habit)
    df = build_session_features(build_features(apply_rules(df, bad_ips)))
    train = df[(df.ts < SPLIT) & df.success]  # 라벨은 쓰지 않는다(비지도)
    login_model, session_model = fit_models(train, seed)
    df["model_score"] = login_model.score(df)
    visited = df.visited_account
    df["session_score"] = float("nan")
    df.loc[visited, "session_score"] = session_model.score(df[visited])
    return R.decide(df)


def _caught(d: pd.Series) -> float:
    return float((d != "allow").mean()) if len(d) else float("nan")


def evaluate(df: pd.DataFrame) -> dict:
    """뒤 30일만 본다. 공격은 '로그인에 성공한 시도'를 잡았는지가 핵심 지표다."""
    t = df[df.ts >= SPLIT]
    ok = t[t.success]
    normal, attack = ok[ok.label == 0], ok[ok.label == 1]
    res = {
        "normal_logins": len(normal),
        "normal_step_up_rate": float((normal.decision != "allow").mean()),
        "normal_block_rate": float((normal.decision == "block").mean()),
        "attack_logins": len(attack),
        "attack_caught_rate": _caught(attack.decision),
        "stuffing_attempts": int((t.attack_type == "stuffing").sum()),
        "stuffing_blocked_rate": float((t[t.attack_type == "stuffing"].decision == "block").mean()),
    }
    for kind in ("stuffing", "ato"):
        res[f"{kind}_success_caught"] = _caught(attack[attack.attack_type == kind].decision)
    # 세션 2차 확인을 켜기 전(로그인 시점 판정만)과 비교
    res["login_only_attack_caught"] = _caught(attack.login_decision)
    res["login_only_normal_step_up"] = float((normal.login_decision != "allow").mean())
    res["login_only_ato_caught"] = _caught(attack[attack.attack_type == "ato"].login_decision)
    res["session_caught_attacks"] = int((attack.decision == "step_up_session").sum())
    res["session_step_up_normal_rate"] = float((normal.decision == "step_up_session").mean())
    # 규칙만 / 모델만 썼을 때와 비교(겹쳐 쓰는 효과 확인)
    for name, col in (("rules_only", "rule_score"), ("model_only", "model_score")):
        res[f"{name}_attack_caught"] = float((attack[col] >= R.STEP_UP).mean())
        res[f"{name}_normal_step_up"] = float((normal[col] >= R.STEP_UP).mean())
    return res


def write_report(df: pd.DataFrame, res: dict, path: Path, no_habit: dict | None = None) -> None:
    """no_habit: 사용자 탐색 습관이 없다고 가정한 데이터의 evaluate 결과(비교용)."""
    pct = lambda k, r=res: f"{r[k]:.1%}"
    t = df[(df.ts >= SPLIT) & df.success & (df.decision != "allow")]
    session = t[t.decision == "step_up_session"]
    samples = pd.concat([t[(t.label == 1) & (t.decision != "step_up_session")].head(3),
                         session[session.label == 1].head(1), t[t.label == 0].head(2)])
    lines = [
        "# 섀도 모드 리포트 (합성 데이터, 뒤 30일)", "",
        "| 지표 | 값 |", "|---|---|",
        f"| 정상 로그인 수 | {res['normal_logins']:,} |",
        f"| 정상 로그인 추가 인증 비율(오탐) | {pct('normal_step_up_rate')} |",
        f"| 정상 로그인 차단 비율 | {pct('normal_block_rate')} |",
        f"| 공격자 로그인 성공 건수 | {res['attack_logins']} |",
        f"| 그중 추가 인증·차단으로 막은 비율(탐지율) | {pct('attack_caught_rate')} |",
        f"| └ 스터핑으로 뚫린 계정 | {pct('stuffing_success_caught')} |",
        f"| └ 표적 탈취(ATO) | {pct('ato_success_caught')} |",
        f"| 스터핑 시도 수 / 차단 비율 | {res['stuffing_attempts']:,} / {pct('stuffing_blocked_rate')} |",
        "", "## 규칙과 모델을 겹쳐 쓴 효과", "",
        "| 방식 | 탐지율 | 오탐 |", "|---|---|---|",
        f"| 규칙만 | {pct('rules_only_attack_caught')} | {pct('rules_only_normal_step_up')} |",
        f"| 모델만 | {pct('model_only_attack_caught')} | {pct('model_only_normal_step_up')} |",
        f"| 규칙+모델+위험도 대응 | {pct('attack_caught_rate')} | {pct('normal_step_up_rate')} |",
        "", "## 로그인 이후 세션 확인(2차 체크포인트)", "",
        "로그인을 통과한 뒤 계정·결제 페이지에 들어가는 순간, 로그인 특징과 세션 특징"
        "(계정 페이지까지 본 페이지 수·걸린 시간, 그 사용자의 평소 대비 차이)으로 한 번 더 점수를 매긴다.", "",
        "| 방식 | 탐지율 | 표적 탈취 | 정상 추가 인증 |", "|---|---|---|---|",
        f"| 로그인 시점만 | {pct('login_only_attack_caught')} | {pct('login_only_ato_caught')} "
        f"| {pct('login_only_normal_step_up')} |",
        f"| + 세션 확인 | {pct('attack_caught_rate')} | {pct('ato_success_caught')} "
        f"| {pct('normal_step_up_rate')} |",
        *([f"| + 세션 확인 (탐색 습관 없음 가정) | {pct('attack_caught_rate', no_habit)} "
           f"| {pct('ato_success_caught', no_habit)} | {pct('normal_step_up_rate', no_habit)} |"]
          if no_habit else []),
        "", f"세션 확인으로 추가로 잡은 공격 {res['session_caught_attacks']}건, "
        f"그 대가로 추가 인증을 받은 정상 로그인 {pct('session_step_up_normal_rate')}.",
        "효과는 '사용자마다 탐색 습관이 일정하다'는 가정에 달려 있다. 피해자 습관을 흉내 내는 공격자는 "
        "세션 특징으로도 잡히지 않는다.",
        "", "## 운영자용 요약 예시", "", f"요약 생성: {provider_label()}", "",
        *[f"- {'공격' if r.label else '정상'} · {llm_summary(r)}" for r in samples.itertuples()],
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    df = run()
    res = evaluate(df)
    for k, v in res.items():
        print(f"{k:28s} {v:.4f}" if isinstance(v, float) else f"{k:28s} {v}")
    no_habit = evaluate(run(nav_habit=False))
    write_report(df, res, Path("reports/shadow_report.md"), no_habit)
    print("wrote reports/shadow_report.md")
