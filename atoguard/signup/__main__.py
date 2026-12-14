"""python -m atoguard.signup → reports/signup_report.md (시드 5개, 약 10초)"""
from pathlib import Path

import pandas as pd

from .detect import HOLD_HOURS, HOLD_RISK, QUICK_REDEEM_PER_DAY, SURGE_PER_HOUR, VERIFY, evaluate, run

SEEDS = (7, 11, 23, 42, 99)
VARIANTS = {"full": ("규칙 + 모델 + 대응(운영값)", {}),
            "no_clean": ("학습 데이터 정제 없음", {"clean_train": False}),
            "no_surge": ("가입 급증 규칙 없음", {"surge_rule": False}),
            "no_wave": ("가입 직후 포인트 사용 모아 보기 없음", {"redeem_wave": False}),
            "no_phone": ("휴대폰 번호 묶기 없음", {"phone_rule": False})}


def main() -> None:
    res = {k: pd.DataFrame([evaluate(run(s, **kw)) for s in SEEDS]) for k, (_, kw) in VARIANTS.items()}
    f = res["full"]
    pct = lambda d, c: (f"{d[c].mean():.1%} ({d[c].min():.1%}~{d[c].max():.1%})" if d[c].notna().any() else "-")
    n = lambda c: f"{f[c].sum():,}"
    lines = [
        "# 회원가입 봇·어뷰징 탐지 섀도 리포트 (합성 데이터, 시드 " + ", ".join(map(str, SEEDS)) + ")", "",
        "뒤 30일 기준, 시드 평균(최소~최대). 공격은 '가입 시점에 추가 인증·차단했거나 웰컴 포인트 지급을 "
        "보류했으면' 막은 것으로 센다.", "",
        "| 대상 | 건수(5개 시드 합) | 막은 비율 |", "|---|---|---|",
        f"| 봇, 쉬운 캠페인 | {n('bot_easy_n')} | {pct(f, 'bot_easy_stopped')} |",
        f"| 봇, 어려운 캠페인(주거용 프록시·기기 변경·사람 속도) | {n('bot_hard_n')} | {pct(f, 'bot_hard_stopped')} |",
        f"| 작업장, 휴대폰 돌려 쓰기 | {n('farm_easy_n')} | {pct(f, 'farm_easy_stopped')} |",
        f"| 작업장, 에뮬레이터로 기기 변경 | {n('farm_hard_n')} | {pct(f, 'farm_hard_stopped')} |",
        f"| **공격 전체** | {n('attack')} | **{pct(f, 'attack_stopped')}** |", "",
        "| 정상 가입이 겪는 불편 | 비율 |", "|---|---|",
        f"| 추가 인증(휴대폰·CAPTCHA) | {pct(f, 'normal_verify')} |",
        f"| └ 그중 가입 급증 때문 | {pct(f, 'normal_surge_verify')} |",
        f"| 차단 | {pct(f, 'normal_block')} |",
        f"| 웰컴 포인트 지급 보류(포인트를 쓴 정상 가입 중) | {pct(f, 'normal_hold')} |", "",
        "## 가입 시점과 포인트 지급 시점의 역할", "",
        "| 공격 | 가입 시점에 막음 | 포인트 보류까지 포함 |", "|---|---|---|",
        f"| 봇 | {pct(f, 'bot_at_signup')} | {pct(f, 'bot_stopped')} |",
        f"| 작업장 | {pct(f, 'farm_at_signup')} | {pct(f, 'farm_stopped')} |", "",
        f"작업장은 사람이 사람 속도로 가입해서 가입 시점 신호가 약하다. 대신 가입 {HOLD_HOURS:.0f}시간 안에 "
        f"웰컴 포인트를 쓰는 경향이 강해서, 위험도 {HOLD_RISK} 이상이면 지급을 보류하는 2차 확인이 효과가 크다.",
        f"또 가입 {HOLD_HOURS:.0f}시간 안의 포인트 사용이 사이트 전체에서 24시간에 {QUICK_REDEEM_PER_DAY}건 이상이면 "
        "위험도와 상관없이 가입 직후 사용을 모두 보류한다(한 건씩은 사람과 같은 느린 가입 봇을 하루 단위로 모아 잡음).", "",
        "## 규칙과 모델, 설계 선택의 효과", "",
        "| 방식 | 공격 막은 비율 | 정상 추가 인증 |", "|---|---|---|",
        f"| 규칙만(가입 시점) | {pct(f, 'rules_only_attack')} | {pct(f, 'rules_only_normal')} |",
        f"| 모델만(가입 시점) | {pct(f, 'model_only_attack')} | {pct(f, 'model_only_normal')} |",
    ]
    for k, (label, _) in VARIANTS.items():
        d = res[k]
        lines.append(f"| {label} | {pct(d, 'attack_stopped')} | {pct(d, 'normal_verify')} |")
    nc, nw, nph = res["no_clean"], res["no_wave"], res["no_phone"]
    lines += ["", f"- **학습 데이터 정제**: 학습 기간 가입의 약 4분의 1이 봇이라, 그대로 학습하면 모델만으로는 "
              f"{pct(nc, 'model_only_attack')}만 잡는다(정제 후 {pct(f, 'model_only_attack')}). "
              "규칙에 하나도 걸리지 않은 가입만으로 학습했다. 라벨은 쓰지 않는다.",
              f"- **가입 급증 규칙**: 사이트 전체 가입이 1시간 {SURGE_PER_HOUR}건 이상이면 모두에게 추가 인증({VERIFY})을 건다. "
              "개별 신호를 모두 피하는 봇도 한꺼번에 몰려오면 잡히지만, 그 시간대 정상 가입도 함께 인증을 받는다.",
              f"- **가입 직후 포인트 사용 모아 보기**: 공격 막은 비율 {pct(nw, 'attack_stopped')} → {pct(f, 'attack_stopped')}, "
              f"정상 포인트 보류 {pct(nw, 'normal_hold')} → {pct(f, 'normal_hold')}. 봇이 몰리는 동안 가입 직후 포인트를 쓴 "
              "정상 사용자도 함께 보류(검토)된다. 합성 데이터의 봇은 대부분 몰려와 이미 잡혀서 배치 효과는 작고, "
              "효과는 적대적 테스트의 느린 가입 봇에서 크다(README).",
              f"- **휴대폰 번호 묶기**: 웰컴 포인트는 문자 인증한 휴대폰 번호 하나당 한 번. 인증이 없거나 010이 아니거나"
              f"(070 인터넷 전화) 그 번호로 이미 신청했으면 언제 쓰든 보류. 공격 막은 비율 {pct(nph, 'attack_stopped')} → "
              f"{pct(f, 'attack_stopped')}, 정상 포인트 보류 {pct(nph, 'normal_hold')} → {pct(f, 'normal_hold')}"
              "(가족이 번호를 같이 쓰거나 070을 쓰는 정상 사용자). 합성 데이터의 봇·작업장은 번호를 돌려 쓰지만 이미 다른 "
              "규칙에 잡혀 배치 효과는 작고, 효과는 적대적 테스트의 '포인트를 늦게 쓰는 느린 봇'에서 크다(README). "
              "계정마다 새 실제 번호(유심)를 사는 봇은 막지 못하고 번호값만큼 비용을 올린다.",
              "", "## 한계", "",
              "- 합성 데이터다. 특히 어려운 봇은 이 생성기에서 몇 시간에 몰려오기 때문에 급증 규칙에 걸린다. "
              "며칠에 걸쳐 조금씩 가입하는 봇은 이 생성기에 없고 적대적 테스트(atoguard.redteam)에서 따로 잰다. "
              "포인트를 몇 시간 기다렸다 쓰는 느린 봇은 휴대폰 번호 묶기로 대부분 잡지만, 계정마다 새 유심을 사는 봇은 "
              "잡지 못한다. 휴대폰 번호도 합성(정상 0.5%는 070, 1%는 다른 가입자와 번호 공유)이다.",
              "- 추가 인증을 받은 봇이 실제로 통과하는지는 알 수 없다(섀도 모드). '막은 비율'은 인증·차단·보류를 "
              "걸었다는 뜻이다.",
              "- 정상 추가 인증이 시드에 따라 3%를 넘기도 한다. 급증 기준(시간당 건수)을 서비스 규모에 맞게 다시 정해야 한다.", ""]
    Path("reports/signup_report.md").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
