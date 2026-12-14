"""실시간 채점기. 로그인 이벤트가 들어올 때마다 하나씩 판정한다.

배치 파이프라인과 같은 RuleState·FeatureState·SessionState·decide를 그대로 쓴다.
그래서 같은 순서로 이벤트를 넣으면 배치 결과와 점수·판정이 똑같다(테스트로 확인).

한 로그인에 대해 세 번 물어볼 수 있다.
  login()          로그인 시점 판정
  sensitive_action() 비밀번호 변경·포인트 사용 같은 민감 행동 직전
  account_page()   계정·결제 페이지에 들어가는 순간(세션 2차 확인)
  verified()       추가 인증을 통과했다고 알려 줌(그때 평소 패턴에 반영)
판정은 매번 그 로그인에 대해 지금까지 아는 정보 전부로 decide()를 다시 돌린 결과라서,
민감 행동과 계정 페이지 호출 순서가 바뀌어도 최종 판정은 같다.

학습(평소 패턴 반영):
  shadow=False(기본, 실제로 막는 운영): 로그인 시점에 통과한 로그인만 반영한다. 추가 인증을 받은
    로그인은 verified()가 와야 반영하고, 차단된 로그인은 반영하지 않는다. 그래야 한 번 막힌
    공격자의 기기·국가가 '평소 패턴'이 되어 재시도가 통과하는 일이 없다.
  shadow=True(섀도 모드, 배치와 비교용): 판정과 상관없이 모두 반영한다. 배치 파이프라인과 같다.
"""
from __future__ import annotations

import copy
import threading
import uuid
from collections import OrderedDict
from types import SimpleNamespace

import pandas as pd

from . import risk as R
from .device import device_secret, proof_matches
from .features import FeatureState, SessionState
from .generate import generate
from .model import AnomalyModel
from .pipeline import SPLIT, fit_models
from .rules import RuleState
from .summarize import template_summary

MAX_OPEN_LOGINS = 100_000


def utc_now() -> pd.Timestamp:
    """시간대 없는 UTC 현재 시각. 내부 기록은 모두 이 기준이다(서버가 놓인 곳의 시간대와 무관)."""
    return pd.Timestamp.now(tz="UTC").tz_localize(None)  # 메모리에 들고 있는 최근 로그인 수(오래된 것부터 버림)


class Scorer:
    def __init__(self, bad_ips: set[str], login_model: AnomalyModel, session_model: AnomalyModel,
                 shadow: bool = False, device_key: bytes | None = None):
        self.shadow = shadow
        # 기기 바인딩(device.py). 있으면 등록된 기기는 로그인마다 기기 증명이 있어야 한다.
        self.device_key = device_key
        self._last_proof: dict[str, pd.Timestamp] = {}  # 사용자별 마지막으로 받은 증명 시각(재전송 차단)
        self.rules = RuleState(bad_ips)
        self.features = FeatureState()
        self.sessions = SessionState()
        self.login_model, self.session_model = login_model, session_model
        self._logins: OrderedDict[str, dict] = OrderedDict()
        self._lock = threading.Lock()

    @classmethod
    def fit(cls, history: pd.DataFrame, bad_ips: set[str], seed: int = 7,
            shadow: bool = False) -> "Scorer":
        """시간순 과거 로그로 상태(사용자 평소 패턴, IP 최근 기록)를 채우고 모델을 학습한다.

        history에는 로그인 열과 세션 열(visited_account, pages_before_account,
        secs_to_account)이 있어야 한다. 라벨은 쓰지 않는다.
        """
        scorer = cls(bad_ips, None, None, shadow=True)
        rows = []
        for r in history.itertuples(index=False):
            f = scorer._observe_login(r)
            if r.visited_account:
                f |= scorer.sessions.update(r.user_id, r.pages_before_account, r.secs_to_account)
            rows.append(f | dict(success=r.success, visited_account=r.visited_account))
        train = pd.DataFrame(rows)
        scorer.login_model, scorer.session_model = fit_models(train[train.success], seed)
        scorer.shadow = shadow  # 과거 로그는 전부 반영해 두고, 이후 동작 방식만 정한다
        return scorer

    @classmethod
    def bootstrap(cls, n_users: int = 500, seed: int = 7, shadow: bool = False,
                  device_key: bytes | None = None) -> "Scorer":
        """합성 데이터 앞 30일로 준비한 채점기. 실서비스라면 로그 저장소의 과거 로그로 fit()한다.

        device_key가 있으면 과거 기록의 기기는 모두 이미 등록된(키를 가진) 기기로 본다.
        """
        df, bad_ips = generate(n_users, seed)
        scorer = cls.fit(df[df.ts < SPLIT], bad_ips, seed, shadow)
        scorer.device_key = device_key
        return scorer

    def clone(self) -> "Scorer":
        """상태(평소 패턴·IP 기록)는 복사하고 모델은 공유하는 사본. 체험용으로 원본을 오염시키지 않는다."""
        with self._lock:
            other = Scorer(self.rules.bad_ips, self.login_model, self.session_model, self.shadow,
                           self.device_key)
            other._last_proof = dict(self._last_proof)
            other.rules = copy.deepcopy(self.rules)
            other.features = copy.deepcopy(self.features)
            other.sessions = copy.deepcopy(self.sessions)
            other._logins = copy.deepcopy(self._logins)
        return other

    def _observe_login(self, r) -> dict:
        score, hits = self.rules.update(r.ts, r.ip, r.user_id, r.success, r.ip_type)
        return self.features.update(r) | dict(rule_score=score, rule_hits=hits)

    # ---- 실시간 호출 ----

    def login(self, event: dict) -> dict:
        """event: user_id, ip, ip_type, country, city, lat, lon, device_id, ua, success, ts(선택).

        같은 사용자의 이전 시도보다 과거 시각이면 ValueError(순서가 뒤집힌 이벤트는 받지 않는다).
        """
        ev = dict(event)
        ev["ts"] = pd.Timestamp(ev.get("ts") or utc_now())
        r = SimpleNamespace(**ev)
        with self._lock:
            last = self.features.last_seen(r.user_id)
            if last is not None and r.ts < last:
                raise ValueError(f"이 계정의 마지막 시도({last})보다 이전 시각의 이벤트입니다.")
            score, hits = self.rules.update(r.ts, r.ip, r.user_id, r.success, r.ip_type)
            check = self._device_check(r)
            if check in ("missing", "invalid"):
                hits = ",".join(h for h in (hits, "device_unverified") if h)
            f = self.features.features(r) | dict(rule_score=score, rule_hits=hits)
            rec = ev | f | dict(action="none", session_score=float("nan"), learned=False,
                                device_check=check, device_unverified=int(check in ("missing", "invalid")))
            rec["model_score"] = float(self.login_model.score(pd.DataFrame([rec]))[0])
            verdict_row = R.decide(pd.DataFrame([rec])).iloc[0]
            self.features.record_attempt(r)
            if r.success and (self.shadow or verdict_row.login_decision == "allow"):
                self._learn(rec)
            login_id = uuid.uuid4().hex
            self._logins[login_id] = rec
            while len(self._logins) > MAX_OPEN_LOGINS:
                self._logins.popitem(last=False)
        return self._judge(login_id, rec)

    def verified(self, login_id: str) -> dict:
        """추가 인증(OTP 등)을 통과한 로그인. 이때 평소 패턴에 반영한다(이미 반영했으면 그대로)."""
        rec = self._get(login_id)
        self._require_session(rec)
        with self._lock:
            if not rec["learned"]:
                self._learn(rec)
        return self._judge(login_id, rec)

    def _device_check(self, r) -> str:
        """off(바인딩 안 씀) / new(등록 안 된 기기) / verified / missing(증명 없음) / invalid(틀림·재사용)."""
        if not self.device_key:
            return "off"
        h = self.features.hist.get(r.user_id)
        if h is None or r.device_id not in h.devices:
            return "new"
        proof = getattr(r, "device_proof", None)
        if not proof:
            return "missing"
        last = self._last_proof.get(r.user_id)
        if (last is not None and r.ts <= last) or not proof_matches(self.device_key, r.user_id, r.device_id,
                                                                     r.ts, proof):
            return "invalid"
        self._last_proof[r.user_id] = r.ts
        return "verified"

    def _learn(self, rec: dict) -> None:
        """평소 패턴에 반영한다. 처음 보는 기기이거나 증명을 못 낸 기기라면 이때 기기 키를 한 번 내려 준다.

        증명을 못 낸 기기(missing·invalid)는 추가 인증이 걸리므로 여기에 오는 건 verified()로 OTP를
        통과한 뒤뿐이다(앱 재설치 등으로 키를 잃은 진짜 사용자의 재등록).
        """
        self.features.learn(SimpleNamespace(**rec))
        rec["learned"] = True
        if self.device_key and rec.get("device_check") in ("new", "missing", "invalid"):
            rec["enroll_secret"] = device_secret(self.device_key, rec["user_id"], rec["device_id"])

    def sensitive_action(self, login_id: str, action: str) -> dict:
        if action not in R.SENSITIVE_ACTIONS:
            raise ValueError(f"민감 행동이 아님: {action}")
        rec = self._get(login_id)
        self._require_session(rec)
        rec["action"] = action
        return self._judge(login_id, rec)

    def account_page(self, login_id: str, pages_before: int, secs: float) -> dict:
        rec = self._get(login_id)
        self._require_session(rec)
        with self._lock:
            s = self.sessions.features(rec["user_id"], pages_before, secs)
        rec |= s | dict(pages_before_account=pages_before, secs_to_account=secs)
        rec["session_score"] = float(self.session_model.score(pd.DataFrame([rec]))[0])
        out = self._judge(login_id, rec)
        # 세션 습관도 통과한 세션만 반영한다(섀도 모드는 전부).
        if self.shadow or (rec["learned"] and out["decision"] == "allow"):
            with self._lock:
                self.sessions.learn(rec["user_id"], pages_before, secs)
        return out

    def _require_session(self, rec: dict) -> None:
        """로그인 뒤 단계(민감 행동·계정 페이지·인증 통과)는 세션이 있는 로그인에서만 부를 수 있다."""
        if not rec["success"]:
            raise ValueError("실패한 로그인에는 세션이 없습니다.")
        if not self.shadow and rec.get("decision") == "block":
            raise ValueError("차단된 로그인에는 세션이 없습니다.")

    def _get(self, login_id: str) -> dict:
        with self._lock:
            return self._logins[login_id]  # 없으면 KeyError

    def _judge(self, login_id: str, rec: dict) -> dict:
        row = R.decide(pd.DataFrame([rec])).iloc[0]
        rec["decision"] = row.decision
        return dict(login_id=login_id, decision=row.decision, login_decision=row.login_decision,
                    risk=float(row.risk), model_score=rec["model_score"],
                    session_score=None if pd.isna(rec["session_score"]) else rec["session_score"],
                    rule_hits=[h for h in rec["rule_hits"].split(",") if h],
                    device_check=rec.get("device_check", "off"),
                    # 등록 직후 한 번만 내려 준다(그 뒤 응답에는 없음)
                    device_secret=rec.pop("enroll_secret", None),
                    summary=template_summary(row))

