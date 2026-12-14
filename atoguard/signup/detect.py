"""회원가입 봇·어뷰징 탐지: 규칙 + 이상 탐지 모델 + 위험도별 대응, 그리고 웰컴 포인트 지급 시점의 2차 확인.

    python -m atoguard.signup        # 시드 5개 → reports/signup_report.md

로그인 탐지와 같은 원칙을 따른다.
- 규칙과 특징은 그 시점까지의 과거 가입만 본다.
- 모델 점수(Isolation Forest, 라벨 없이 학습)만으로는 차단하지 않는다. 강한 규칙 근거가 있어야 차단.
- 가입 시점: 통과 / 추가 인증(휴대폰·CAPTCHA) / 차단.
- 포인트 지급 시점: 가입 위험도가 중간 이상인데 가입 직후(2시간 안) 웰컴 포인트를 쓰면 지급을 보류하고 검토.
"""
from __future__ import annotations

import bisect
import hashlib
import hmac
import math
import re
from collections import defaultdict, deque

import numpy as np
import pandas as pd

from ..model import AnomalyModel
from ..pipeline import SPLIT
from .generate import DISPOSABLE, generate

SIGNUP_FEATURES = ["form_secs_log", "inputs_log", "email_digits", "disposable", "is_datacenter",
                   "ip_signups_24h", "subnet_signups_1h", "device_accounts", "stem_recent_1h",
                   "referral_uses_3d", "site_signups_1h"]
STRONG = {"disposable_email": "일회용 메일", "ip_burst": "같은 IP로 24시간 내 가입 5건 이상",
          "device_reuse": "같은 기기로 이미 계정 3개 이상", "email_pattern": "1시간 내 같은 이름 메일 3건 이상"}
# 사이트 전체 가입이 몰릴 때(시간당 20건 이상, 평소 최대 10건 남짓)는 모두에게 추가 인증을 건다.
# 개별 신호를 다 피하는 봇도 한꺼번에 몰려오면 여기서 걸린다. 며칠에 걸쳐 조금씩 가입하면 못 잡는다.
SURGE = {"signup_surge": "사이트 전체 가입 급증(1시간 20건 이상)"}
SURGE_PER_HOUR = 20
MEDIUM = {"datacenter_ip": "데이터센터 IP", "too_fast": "가입 양식을 5초 안에 작성",
          "referral_burst": "같은 추천 코드가 3일 내 5회 이상 쓰임"}
VERIFY, BLOCK = 0.97, 0.995   # 가입 시점 추가 인증 / 차단
HOLD_RISK, HOLD_HOURS = 0.7, 2.0  # 포인트 지급 보류: 위험도 0.7 이상이면서 가입 2시간 안에 사용
# 가입 직후(HOLD_HOURS 안) 포인트 사용이 사이트 전체에서 24시간에 이만큼 이상이면, 위험도와 상관없이
# 가입 직후 사용은 모두 지급 보류. 한 건씩은 사람과 같은 '느린 가입 봇'을 하루 단위로 모아서 잡는다.
# 정상 가입만 보면 24시간 최대 2~4건(시드 5개)이라 그보다 높게 잡았다. 서비스 규모에 맞게 다시 정해야 한다.
QUICK_REDEEM_PER_DAY = 5
QUICK_REDEEM_WINDOW = pd.Timedelta(hours=24)
# 웰컴 포인트는 휴대폰 인증 번호 하나당 한 번. 인증이 없거나, 휴대폰(010)이 아니거나(070 인터넷 전화 등),
# 그 번호로 이미 다른 계정이 신청했으면 가입 직후든 아니든 지급 보류. 포인트를 늦게 쓰는 느린 봇(4c)을 막는다.
PHONE_REASONS = {"none": "휴대폰 인증 없음", "voip": "인터넷 전화(070) 번호", "other": "휴대폰(010)이 아닌 번호"}


def _window(q: deque, ts, width):
    while q and ts - q[0][0] > width:
        q.popleft()
    return q


class SignupState:
    """IP·서브넷·메일 이름·추천 코드·기기·사이트 전체의 최근 가입 기록을 들고 가입을 하나씩 처리한다.

    배치와 실시간 API가 같이 쓴다. 로그인과 달리 '평소 패턴'을 배우지 않고 시도 횟수만 세므로,
    차단된 가입도 그대로 센다(막힌 시도가 많을수록 더 엄격해질 뿐 느슨해지지 않는다).
    """

    def __init__(self):
        self.by_ip, self.by_subnet, self.by_stem, self.by_ref = (defaultdict(deque) for _ in range(4))
        self.site: deque = deque()
        self.devices: dict[str, int] = defaultdict(int)

    def update(self, r) -> dict:
        """r: ts, email, ip, ip_type, device_id, form_secs, input_events, referral_code 속성을 가진 가입."""
        local, domain = r.email.split("@")
        stem = re.sub(r"[^a-z]", "", local.lower())
        subnet = r.ip.rsplit(".", 1)[0]
        ip_q = _window(self.by_ip[r.ip], r.ts, pd.Timedelta(hours=24))
        sub_q = _window(self.by_subnet[subnet], r.ts, pd.Timedelta(hours=1))
        stem_q = _window(self.by_stem[stem], r.ts, pd.Timedelta(hours=1))
        ref_q = _window(self.by_ref[r.referral_code], r.ts, pd.Timedelta(days=3)) if r.referral_code else deque()
        site_q = _window(self.site, r.ts, pd.Timedelta(hours=1))
        f = dict(
            form_secs_log=math.log1p(r.form_secs), inputs_log=math.log1p(r.input_events),
            email_digits=sum(ch.isdigit() for ch in local), disposable=int(domain in DISPOSABLE),
            is_datacenter=int(r.ip_type == "datacenter"), ip_signups_24h=len(ip_q),
            subnet_signups_1h=len(sub_q), device_accounts=self.devices[r.device_id],
            stem_recent_1h=len(stem_q), referral_uses_3d=len(ref_q), site_signups_1h=len(site_q))
        for q in (ip_q, sub_q, stem_q, site_q):
            q.append((r.ts,))
        if r.referral_code:
            ref_q.append((r.ts,))
        self.devices[r.device_id] += 1
        return f


class RewardState:
    """사이트 전체의 '가입 직후 포인트 사용' 시각을 들고, 각 사용 직전 24시간 동안 몇 건이었는지 센다.

    배치와 실시간이 같이 쓴다. 실시간 요청은 대체로 시간순이지만 조금 뒤섞여도 되도록 정렬 목록으로 둔다.
    """

    def __init__(self):
        self.times: list[pd.Timestamp] = []

    def update(self, when: pd.Timestamp, hours_after_signup: float) -> int:
        """when 직전 24시간의 가입 직후 사용 건수(자기 자신 제외)를 돌려주고, 이번 사용이 가입 직후면 기록한다."""
        lo = bisect.bisect_right(self.times, when - QUICK_REDEEM_WINDOW)
        hi = bisect.bisect_left(self.times, when)
        count = hi - lo
        if hours_after_signup < HOLD_HOURS:
            bisect.insort(self.times, when)
            cut = bisect.bisect_right(self.times, self.times[-1] - 2 * QUICK_REDEEM_WINDOW)
            del self.times[:cut]  # 오래된 기록은 버린다(조금 늦게 온 요청을 위해 창의 2배까지는 둔다)
        return count


def normalize_phone(raw) -> str:
    """숫자만 남기고 국가 번호(+82)를 국내 형식으로. 빈 값이면 빈 문자열."""
    if raw is None or (isinstance(raw, float) and math.isnan(raw)):
        return ""
    d = re.sub(r"\D", "", str(raw))
    if d.startswith("82"):
        d = "0" + d[2:]
    return d


def phone_type(phone: str) -> str:
    """none(인증 없음) / mobile(010) / voip(070) / other."""
    if not phone:
        return "none"
    if phone.startswith("010") and len(phone) == 11:
        return "mobile"
    return "voip" if phone.startswith("070") else "other"


class PhoneState:
    """웰컴 포인트 신청에 쓰인 휴대폰 번호별 신청 횟수. 번호는 원본 대신 HMAC 값만 둔다."""

    def __init__(self, key: bytes = b"atoguard-phone"):
        self.key = key
        self.claims: dict[str, int] = defaultdict(int)

    def _h(self, phone: str) -> str:
        return hmac.new(self.key, phone.encode(), hashlib.sha256).hexdigest()

    def update(self, phone: str) -> int:
        """이 번호로 앞서 신청한 횟수를 돌려주고 이번 신청을 더한다. 인증 없음은 세지 않는다."""
        if not phone:
            return 0
        h = self._h(phone)
        prior = self.claims[h]
        self.claims[h] += 1
        return prior

    def prior(self, phone: str) -> int:
        return self.claims.get(self._h(phone), 0) if phone else 0


def redeem_signals(df: pd.DataFrame) -> pd.DataFrame:
    """배치용: 포인트를 쓴 가입마다 그 순간의 신호. 포인트 사용 시각 순서로 센다. 안 쓴 가입은 NaN.

    quick_redeems_24h  직전 24시간 사이트 전체 가입 직후 사용 건수
    phone_type         인증한 번호 종류(none·mobile·voip·other)
    phone_prior_claims 그 번호로 앞서 웰컴 포인트를 신청한 횟수
    """
    used = df[df.redeem_hours.notna()]
    when = used.ts + pd.to_timedelta(used.redeem_hours, unit="h")
    rewards, phones = RewardState(), PhoneState()
    out = pd.DataFrame({"quick_redeems_24h": np.nan, "phone_type": None, "phone_prior_claims": np.nan},
                       index=df.index)
    has_phone = "phone" in df
    for i in when.sort_values(kind="stable").index:
        ph = normalize_phone(used.phone[i]) if has_phone else ""
        out.loc[i] = [rewards.update(when[i], used.redeem_hours[i]), phone_type(ph), phones.update(ph)]
    return out


def quick_redeem_counts(df: pd.DataFrame) -> pd.Series:
    return redeem_signals(df).quick_redeems_24h


def build_signup_features(df: pd.DataFrame) -> pd.DataFrame:
    """시간순 가입 df에 SIGNUP_FEATURES를 붙인다. 과거 가입만 본다."""
    state = SignupState()
    out = [state.update(r) for r in df.itertuples(index=False)]
    return pd.concat([df, pd.DataFrame(out, index=df.index)], axis=1)


def apply_signup_rules(df: pd.DataFrame, surge_rule: bool = True) -> pd.DataFrame:
    hits = pd.DataFrame({
        "disposable_email": df.disposable == 1, "ip_burst": df.ip_signups_24h >= 5,
        "device_reuse": df.device_accounts >= 3, "email_pattern": df.stem_recent_1h >= 3,
        "datacenter_ip": df.is_datacenter == 1, "too_fast": df.form_secs < 5,
        "referral_burst": df.referral_uses_3d >= 5, "signup_surge": df.site_signups_1h >= SURGE_PER_HOUR})
    strong = hits[list(STRONG)].any(axis=1)
    surge = hits[list(SURGE)].any(axis=1) & surge_rule
    medium = hits[list(MEDIUM)].any(axis=1)
    if not surge_rule:
        hits["signup_surge"] = False
    names = hits.apply(lambda row: ",".join(k for k, v in row.items() if v), axis=1)
    # 강한 규칙 1.0(차단 가능), 급증 VERIFY(추가 인증까지만), 중간 0.7(포인트 지급 보류 판단에만 쓰임)
    score = np.select([strong, surge, medium], [1.0, VERIFY, 0.7], 0.0)
    return df.assign(rule_score=score, strong_rule=strong, rule_hits=names)


def decide_signup(df: pd.DataFrame, verify: float = VERIFY, block: float = BLOCK) -> pd.DataFrame:
    risk = np.maximum(df.rule_score, df.model_score)
    decision = np.select([(risk >= block) & df.strong_rule, risk >= verify], ["block", "verify"], "allow")
    quick = df.redeem_hours < HOLD_HOURS  # NaN(포인트 안 씀)은 False
    # 가입 직후 사용이 사이트 전체에서 몰리는 중이면 위험도와 상관없이 보류(느린 가입 봇)
    wave = (df["quick_redeems_24h"] >= QUICK_REDEEM_PER_DAY) if "quick_redeems_24h" in df else False
    hold = (decision != "block") & quick & ((risk >= HOLD_RISK) | wave)
    if "phone_type" in df:  # 휴대폰 묶기: 언제 쓰든(가입 직후가 아니어도) 적용
        used = df.redeem_hours.notna()
        bad_phone = used & ((df["phone_type"] != "mobile") | (df["phone_prior_claims"].fillna(0) >= 1))
        hold = hold | ((decision != "block") & bad_phone)
    return df.assign(risk=risk, decision=decision, reward_hold=hold)


def run(seed: int = 7, clean_train: bool = True, surge_rule: bool = True,
        redeem_wave: bool = True, phone_rule: bool = True) -> pd.DataFrame:
    """clean_train, surge_rule, redeem_wave, phone_rule은 효과 비교용 스위치. 운영값은 모두 True."""
    df = apply_signup_rules(build_signup_features(generate(seed)), surge_rule)
    # 라벨은 쓰지 않는다. 다만 학습 기간 가입의 약 4분의 1이 봇이라, 그대로 학습하면 '상위 3%'가 봇 무리 안에
    # 들어가 모델이 무뎌진다. 규칙에 하나도 걸리지 않은 가입만으로 학습한다(라벨 없이 할 수 있는 정제).
    train = df[(df.ts < SPLIT) & ((df.rule_score == 0) | (not clean_train))]
    df["model_score"] = AnomalyModel(seed, SIGNUP_FEATURES).fit(train).score(df)
    if redeem_wave or phone_rule:
        # 차단된 가입은 계정이 없어 포인트를 쓸 수 없으므로 세지 않는다(실시간 API도 409로 거절)
        alive = decide_signup(df).decision != "block"
        sig = redeem_signals(df[alive]).reindex(df.index)
        if redeem_wave:
            df["quick_redeems_24h"] = sig.quick_redeems_24h
        if phone_rule:
            df["phone_type"], df["phone_prior_claims"] = sig.phone_type, sig.phone_prior_claims
    return decide_signup(df)


def evaluate(df: pd.DataFrame) -> dict:
    """뒤 30일. 공격은 '가입 단계에서 막았거나(추가 인증·차단) 포인트 지급을 보류했는가'로 센다."""
    t = df[df.ts >= SPLIT]
    stopped = (t.decision != "allow") | t.reward_hold
    normal, attack = t.label == 0, t.label == 1
    res = {"normal": int(normal.sum()), "attack": int(attack.sum()),
           "normal_verify": float((t.decision[normal] != "allow").mean()),
           "normal_block": float((t.decision[normal] == "block").mean()),
           "normal_hold": float(t.reward_hold[normal & t.redeem_hours.notna()].mean()),
           "attack_stopped": float(stopped[attack].mean())}
    for kind in ("bot", "farm"):
        for hard in (False, True):
            m = (t.attack_type == kind) & (t.hard == hard)
            res[f"{kind}_{'hard' if hard else 'easy'}_n"] = int(m.sum())
            res[f"{kind}_{'hard' if hard else 'easy'}_stopped"] = float(stopped[m].mean()) if m.any() else np.nan
        m = t.attack_type == kind
        res[f"{kind}_at_signup"] = float((t.decision[m] != "allow").mean())
        res[f"{kind}_stopped"] = float(stopped[m].mean())
    surge = t.rule_hits.str.contains("signup_surge")
    res["normal_surge_verify"] = float(surge[normal].mean())
    # 규칙만 / 모델만(가입 시점, 추가 인증 기준)
    for name, score in (("rules_only", t.rule_score), ("model_only", t.model_score)):
        res[f"{name}_attack"] = float((score[attack] >= VERIFY).mean())
        res[f"{name}_normal"] = float((score[normal] >= VERIFY).mean())
    return res
