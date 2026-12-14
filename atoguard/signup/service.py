"""실시간 회원가입 채점기. 가입이 들어올 때마다 하나씩 판정한다.

배치(detect.run)와 같은 SignupState·apply_signup_rules·decide_signup을 그대로 쓴다.
같은 순서로 가입을 넣으면 배치와 판정·포인트 보류가 똑같다(테스트로 확인).

한 가입에 대해 두 번 물어볼 수 있다.
  signup()  가입 시점: 통과 / 추가 인증(휴대폰·CAPTCHA) / 차단
  reward()  웰컴 포인트를 쓰려는 순간: 가입 위험도가 중간 이상인데 가입 직후면 지급 보류
"""
from __future__ import annotations

import copy
import os
import secrets
import threading
import uuid
from collections import OrderedDict
from types import SimpleNamespace

import numpy as np
import pandas as pd

from ..model import AnomalyModel
from ..service import utc_now
from ..pipeline import SPLIT
from .detect import (HOLD_HOURS, MEDIUM, PHONE_REASONS, QUICK_REDEEM_PER_DAY, SIGNUP_FEATURES, STRONG,
                     SURGE, PhoneState, RewardState, SignupState, apply_signup_rules, decide_signup,
                     normalize_phone, phone_type)
from .generate import generate

MAX_OPEN_SIGNUPS = 100_000
REASONS = STRONG | SURGE | MEDIUM


def explain(decision: str, risk: float, hits: list[str], reward_hold: bool | None = None,
            redeem_hours: float | None = None, quick_24h: int | None = None,
            phone_kind: str | None = None, phone_prior: int | None = None) -> str:
    """운영자용 한 줄 근거."""
    why = [REASONS[h] for h in hits] or ["규칙 근거 없음, 평소 가입과 다른 정도(모델 점수)로 판단"]
    line = f"[{decision}] 가입 위험도 {risk:.3f}: {', '.join(why)}."
    if reward_hold is not None:
        when = f"가입 {redeem_hours:.1f}시간 뒤 포인트 사용"
        line += f" {when} → {'지급 보류' if reward_hold else '지급'}."
        if (reward_hold and quick_24h is not None and quick_24h >= QUICK_REDEEM_PER_DAY
                and redeem_hours < HOLD_HOURS):
            line += f" (지난 24시간 가입 직후 포인트 사용 {quick_24h}건, 기준 {QUICK_REDEEM_PER_DAY}건)"
        if reward_hold and phone_kind in PHONE_REASONS:
            line += f" ({PHONE_REASONS[phone_kind]})"
        elif reward_hold and phone_prior:
            line += f" (같은 휴대폰 번호로 이미 웰컴 포인트 신청 {phone_prior}회)"
    return line


class SignupScorer:
    def __init__(self, model: AnomalyModel):
        self.state = SignupState()
        self.rewards = RewardState()  # 사이트 전체 가입 직후 포인트 사용(느린 가입 봇)
        # 웰컴 포인트 신청 번호(원본 대신 HMAC). 키가 없으면 프로세스마다 새로 만든다(재시작하면 기록도 초기화)
        key = os.environ.get("ATO_PHONE_KEY", "").encode() or secrets.token_bytes(32)
        self.phones = PhoneState(key)
        self.model = model
        self.last_ts = None
        self._signups: OrderedDict[str, dict] = OrderedDict()
        self._lock = threading.Lock()

    @classmethod
    def fit(cls, history: pd.DataFrame, seed: int = 7, until: pd.Timestamp | None = None) -> "SignupScorer":
        """시간순 과거 가입으로 상태를 채우고, 규칙에 걸리지 않은 가입만으로 모델을 학습한다(라벨 없음).

        until: 이 시각 전에 일어난 포인트 사용까지 기록에 넣는다(기본: 마지막 가입 시각).
        """
        scorer = cls(None)
        until = until if until is not None else history.ts.max()
        feats = pd.DataFrame([scorer.state.update(r) for r in history.itertuples(index=False)],
                             index=history.index)
        ruled = apply_signup_rules(pd.concat([history, feats], axis=1))
        scorer.model = AnomalyModel(seed, SIGNUP_FEATURES).fit(ruled[ruled.rule_score == 0])
        scorer.last_ts = history.ts.max() if len(history) else None
        # 과거 포인트 사용을 기록에 넣는다. 차단된 가입은 계정이 없으므로 뺀다(배치와 같게)
        scored = decide_signup(ruled.assign(model_score=scorer.model.score(ruled), redeem_hours=np.nan))
        used = history[history.redeem_hours.notna() & (scored.decision != "block")]
        when = used.ts + pd.to_timedelta(used.redeem_hours, unit="h")
        for i in when[when < until].sort_values(kind="stable").index:
            scorer.record_redemption(when[i], used.redeem_hours[i], used.phone[i] if "phone" in used else "")
        return scorer

    def record_redemption(self, when, hours_after_signup: float, phone="") -> tuple[int, str, int]:
        """포인트 사용 하나를 기록에 넣고 (직전 24시간 가입 직후 사용 수, 번호 종류, 그 번호의 앞선 신청 수)."""
        ph = normalize_phone(phone)
        return (self.rewards.update(pd.Timestamp(when), hours_after_signup), phone_type(ph),
                self.phones.update(ph))

    @classmethod
    def bootstrap(cls, seed: int = 7) -> "SignupScorer":
        """합성 가입 앞 30일로 준비한 채점기. 실서비스라면 과거 가입 로그로 fit()한다."""
        df = generate(seed)
        return cls.fit(df[df.ts < SPLIT], seed, until=SPLIT)

    def clone(self) -> "SignupScorer":
        """상태는 복사하고 모델은 공유하는 사본(대시보드 체험용)."""
        with self._lock:
            other = SignupScorer(self.model)
            other.state = copy.deepcopy(self.state)
            other.rewards = copy.deepcopy(self.rewards)
            other.phones = copy.deepcopy(self.phones)
            other.last_ts = self.last_ts
            other._signups = copy.deepcopy(self._signups)
        return other

    def quick_redeems_before(self, ts) -> int:
        """ts 직전 24시간 동안 사이트 전체의 가입 직후 포인트 사용 건수(기록은 바꾸지 않음)."""
        with self._lock:
            return copy.deepcopy(self.rewards).update(pd.Timestamp(ts), float("inf"))

    def signup(self, event: dict) -> dict:
        """event: email, ip, ip_type, country, device_id, form_secs, input_events, referral_code, ts(선택).

        사이트 전체 가입 급증을 시간 창으로 세므로, 지금까지 받은 가장 늦은 가입보다 과거 시각이면 ValueError.
        """
        ev = dict(event)
        ev["ts"] = pd.Timestamp(ev.get("ts") or utc_now())
        ev["referral_code"] = ev.get("referral_code") or ""
        with self._lock:
            if self.last_ts is not None and ev["ts"] < self.last_ts:
                raise ValueError(f"마지막으로 받은 가입({self.last_ts})보다 이전 시각입니다.")
            f = self.state.update(SimpleNamespace(**ev))
            self.last_ts = ev["ts"]
            rec = apply_signup_rules(pd.DataFrame([ev | f])).iloc[0].to_dict()
            rec["model_score"] = float(self.model.score(pd.DataFrame([rec]))[0])
            signup_id = uuid.uuid4().hex
            self._signups[signup_id] = rec
            while len(self._signups) > MAX_OPEN_SIGNUPS:
                self._signups.popitem(last=False)
        return self._judge(signup_id, rec, redeem_hours=np.nan)

    def reward(self, signup_id: str, ts=None, phone: str | None = None) -> dict:
        """웰컴 포인트를 쓰려는 순간. ts는 사용 시각(비우면 지금), phone은 문자로 인증한 휴대폰 번호.

        번호가 없거나 휴대폰(010)이 아니거나 그 번호로 이미 신청한 적이 있으면 지급 보류.
        """
        with self._lock:
            rec = self._signups[signup_id]  # 없으면 KeyError
        ts = pd.Timestamp(ts or utc_now())
        hours = (ts - rec["ts"]).total_seconds() / 3600
        if hours < 0:
            raise ValueError("포인트 사용 시각이 가입 시각보다 이릅니다.")
        with self._lock:
            if "quick_24h" not in rec:  # 같은 가입의 포인트 사용을 두 번 세지 않는다
                if rec.get("decision") != "block":
                    rec["quick_24h"], rec["phone_kind"], rec["phone_prior"] = self.record_redemption(ts, hours, phone)
                else:
                    rec["quick_24h"], rec["phone_kind"], rec["phone_prior"] = 0, "none", 0
        out = self._judge(signup_id, rec, redeem_hours=hours)
        if out["decision"] == "block":
            raise ValueError("차단된 가입에는 계정이 없습니다.")
        return out

    def _judge(self, signup_id: str, rec: dict, redeem_hours: float) -> dict:
        used = not np.isnan(redeem_hours)
        quick = rec.get("quick_24h", np.nan) if used else np.nan
        kind, prior = (rec.get("phone_kind"), rec.get("phone_prior")) if used else (None, np.nan)
        row = decide_signup(pd.DataFrame([rec | dict(redeem_hours=redeem_hours, quick_redeems_24h=quick,
                                                     phone_type=kind, phone_prior_claims=prior)])).iloc[0]
        rec["decision"] = row.decision
        hits = [h for h in row.rule_hits.split(",") if h]
        hold = None if np.isnan(redeem_hours) else bool(row.reward_hold)
        return dict(signup_id=signup_id, decision=row.decision, risk=float(row.risk),
                    model_score=float(row.model_score), rule_hits=hits, reward_hold=hold,
                    redeem_hours=None if hold is None else redeem_hours,
                    phone_check=kind if used else None, phone_prior_claims=int(prior) if used else None,
                    summary=explain(row.decision, float(row.risk), hits, hold, redeem_hours,
                                    None if np.isnan(quick) else int(quick), kind,
                                    None if not used else int(prior)))
