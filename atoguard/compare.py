"""비지도 Isolation Forest와 지도학습 XGBoost를 같은 조건에서 비교한다.

    python -m atoguard.compare        # → reports/model_comparison.md (시드 5개, 약 1분)

공정하게 비교하려고 다음을 맞춘다.
- 같은 특징(FEATURES), 같은 학습 기간(앞 30일), 같은 평가 기간(뒤 30일).
- 점수를 둘 다 '학습 기간 성공 로그인 점수의 백분위'로 바꿔서 같은 임계값·위험도 대응(decide)에 넣는다.
  그래서 정상 로그인 추가 인증 비율이 비슷해지고, 탐지율을 같은 오탐 수준에서 비교할 수 있다.
- 세션 2차 확인 모델은 그대로 둔다(로그인 시점 모델만 바꿈).

XGBoost는 라벨이 필요하다. 합성 데이터라 정답이 있지만 실서비스에서는 확인된 탈취 사례가 적고 늦게 모인다.
그래서 '어려운 표적 탈취(국내 IP)를 학습 라벨에서 뺀' 경우도 돌려서, 본 적 없는 공격 유형에 얼마나 약한지 본다.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score
from xgboost import XGBClassifier

from . import risk as R
from .features import FEATURES
from .pipeline import SPLIT, evaluate, run

SEEDS = (7, 11, 23, 42, 99)
VARIANTS = {
    "if": "Isolation Forest (비지도, 현재)",
    "xgb": "XGBoost (지도학습)",
    "xgb_unseen": "XGBoost, 어려운 표적 탈취를 학습에서 뺌",
    "both": "IF + XGBoost (둘 중 높은 점수)",
}


def is_hard_ato(df: pd.DataFrame) -> pd.Series:
    """피해자와 같은 국내 IP로 들어온 표적 탈취(생성기의 어려운 케이스)."""
    return (df.attack_type == "ato") & (df.country == "KR")


def to_percentile(train_scores: np.ndarray, scores: np.ndarray) -> np.ndarray:
    ref = np.sort(train_scores)
    return np.searchsorted(ref, scores, side="right") / len(ref)


def fit_xgb(train: pd.DataFrame, seed: int) -> XGBClassifier:
    """학습 기간 전체 이벤트(성공·실패)로 학습한다. 실패한 공격 시도도 라벨이 있는 공격이다."""
    pos = int(train.label.sum())
    model = XGBClassifier(n_estimators=300, max_depth=4, learning_rate=0.05, subsample=0.8,
                          colsample_bytree=0.8, scale_pos_weight=(len(train) - pos) / max(pos, 1),
                          random_state=seed, n_jobs=4, eval_metric="aucpr")
    return model.fit(train[FEATURES], train.label)


def compare_seed(df: pd.DataFrame, seed: int) -> list[dict]:
    """run()으로 점수가 붙은 df 하나에서 변형별 지표를 낸다."""
    train = df[df.ts < SPLIT]
    in_ref = ((df.ts < SPLIT) & df.success).to_numpy()  # 백분위 기준: 학습 기간 성공 로그인
    raw = {"if": df.model_score.to_numpy()}
    for name, rows in (("xgb", train), ("xgb_unseen", train[~is_hard_ato(train)])):
        p = fit_xgb(rows, seed).predict_proba(df[FEATURES])[:, 1]
        raw[name] = to_percentile(p[in_ref], p)
    both = np.maximum(raw["if"], raw["xgb"])
    raw["both"] = to_percentile(both[in_ref], both)  # 두 번 기회가 생기는 만큼 다시 보정

    test = ((df.ts >= SPLIT) & df.success).to_numpy()
    sub = df[test]
    y = sub.label.to_numpy()
    normal, attack = y == 0, y == 1
    ato, hard = (sub.attack_type == "ato").to_numpy(), is_hard_ato(sub).to_numpy()

    def flags(score, t):
        return (R.decide(sub.assign(model_score=score), step_up=t).login_decision != "allow").to_numpy()

    target = flags(raw["if"][test], R.STEP_UP)[normal].mean()  # 현재 모델의 정상 추가 인증 비율
    out = []
    for name, score in raw.items():
        sc = score[test]
        asis = flags(sc, R.STEP_UP)
        lo, hi = 0.5, 0.99999  # 정상 추가 인증 비율이 target과 같아지는 임계값(이분 탐색)
        for _ in range(25):
            mid = (lo + hi) / 2
            lo, hi = (mid, hi) if flags(sc, mid)[normal].mean() > target else (lo, mid)
        m = flags(sc, hi)
        out.append(dict(
            seed=seed, variant=name, roc_auc=roc_auc_score(y, sc), pr_auc=average_precision_score(y, sc),
            threshold=hi, caught=m[attack].mean(), ato_caught=m[ato].mean(), normal_step_up=m[normal].mean(),
            hard_ato=int(hard.sum()), hard_ato_caught=int(m[hard].sum()),
            asis_caught=asis[attack].mean(), asis_ato_caught=asis[ato].mean(),
            asis_normal_step_up=asis[normal].mean(),
            train_positives=int(train.label.sum()),
        ))
    return out


def write_report(res: pd.DataFrame, path: Path) -> None:
    pct = lambda v: f"{v:.1%}"
    num = lambda v: f"{v:.3f}"
    g = res.groupby("variant")
    mean, lo, hi = g.mean(numeric_only=True), g.min(numeric_only=True), g.max(numeric_only=True)
    rng = lambda col, v, f=pct: f"{f(mean.loc[v, col])} ({f(lo.loc[v, col])}~{f(hi.loc[v, col])})"
    lines = ["# 모델 비교: Isolation Forest vs XGBoost (합성 데이터, 시드 " + ", ".join(map(str, SEEDS)) + ")", "",
             "같은 특징(FEATURES), 같은 학습 기간(앞 30일)·평가 기간(뒤 30일), 같은 규칙·위험도 대응을 쓰고 "
             "로그인 시점 모델만 바꿨다. 값은 시드 평균(최소~최대), 세션 확인은 제외했다.", "",
             "## 같은 오탐에서 비교 (주 결과)", "",
             "모델마다 추가 인증 임계값을 조정해서, 정상 로그인 추가 인증 비율을 그 시드의 현재 모델(IF)과 같게 맞췄다. "
             "평가 기간 라벨로 임계값을 맞춘 것이라 '점수 순위가 얼마나 좋은가'를 보는 비교다. "
             "점수가 몇 개 값에 몰려 있으면 비율을 정확히 맞출 수 없어서, 정상 추가 인증이 조금 낮게 맞춰진 모델이 있다.", "",
             "| 모델 | ROC-AUC | PR-AUC | 탐지율 | 표적 탈취 | 어려운 표적 탈취 | 정상 추가 인증 |",
             "|---|---|---|---|---|---|---|"]
    for v, label in VARIANTS.items():
        lines.append(f"| {label} | {rng('roc_auc', v, num)} | {rng('pr_auc', v, num)} | {rng('caught', v)} "
                     f"| {rng('ato_caught', v)} | {int(g.hard_ato_caught.sum()[v])}/{int(g.hard_ato.sum()[v])}건 "
                     f"| {rng('normal_step_up', v)} |")
    lines += ["", "## 운영 임계값(0.97)을 그대로 썼을 때", "",
              "점수를 학습 기간 성공 로그인의 백분위로 바꿔 임계값 0.97을 그대로 적용했다. 실제 운영에서는 이쪽이다.", "",
              "| 모델 | 탐지율 | 표적 탈취 | 정상 추가 인증 |", "|---|---|---|---|"]
    for v, label in VARIANTS.items():
        lines.append(f"| {label} | {rng('asis_caught', v)} | {rng('asis_ato_caught', v)} "
                     f"| {rng('asis_normal_step_up', v)} |")
    lines += ["", f"학습 기간 공격 라벨 수(시드 평균): {res.groupby('seed').train_positives.first().mean():,.0f}건 "
              "(대부분 크리덴셜 스터핑 실패 시도). '어려운 표적 탈취'는 뒤 30일에 국내 IP로 들어온 표적 탈취를 "
              "시드 5개 합친 건수다.", ""]
    path.write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    rows = []
    for s in SEEDS:
        rows += compare_seed(run(seed=s), s)
    res = pd.DataFrame(rows)
    out = Path("reports")
    res.to_csv(out / "model_comparison.csv", index=False)
    write_report(res, out / "model_comparison.md")
    print((out / "model_comparison.md").read_text())
