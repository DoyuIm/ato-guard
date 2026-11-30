"""실시간 채점기. 로그인 이벤트가 들어올 때마다 하나씩 판정한다.

배치 파이프라인과 같은 RuleState·FeatureState·SessionState·decide를 그대로 쓴다.
그래서 같은 순서로 이벤트를 넣으면 배치 결과와 점수·판정이 똑같다(테스트로 확인).

한 로그인에 대해 세 번 물어볼 수 있다.
  login()          로그인 시점 판정
  sensitive_action() 비밀번호 변경·포인트 사용 같은 민감 행동 직전
  account_page()   계정·결제 페이지에 들어가는 순간(세션 2차 확인)
판정은 매번 그 로그인에 대해 지금까지 아는 정보 전부로 decide()를 다시 돌린 결과라서,
민감 행동과 계정 페이지 호출 순서가 바뀌어도 최종 판정은 같다.
"""
from __future__ import annotations

import threading
import uuid
from collections import OrderedDict
from types import SimpleNamespace

import pandas as pd

from . import risk as R
from .features import FeatureState, SessionState
from .generate import generate
from .model import AnomalyModel
from .pipeline import SPLIT, fit_models
from .rules import RuleState
from .summarize import template_summary

MAX_OPEN_LOGINS = 100_000  # 메모리에 들고 있는 최근 로그인 수(오래된 것부터 버림)


class Scorer:
    def __init__(self, bad_ips: set[str], login_model: AnomalyModel, session_model: AnomalyModel):
        self.rules = RuleState(bad_ips)
        self.features = FeatureState()
        self.sessions = SessionState()
        self.login_model, self.session_model = login_model, session_model
        self._logins: OrderedDict[str, dict] = OrderedDict()
        self._lock = threading.Lock()

    @classmethod
    def fit(cls, history: pd.DataFrame, bad_ips: set[str], seed: int = 7) -> "Scorer":
        """시간순 과거 로그로 상태(사용자 평소 패턴, IP 최근 기록)를 채우고 모델을 학습한다.

        history에는 로그인 열과 세션 열(visited_account, pages_before_account,
        secs_to_account)이 있어야 한다. 라벨은 쓰지 않는다.
        """
        scorer = cls(bad_ips, None, None)
        rows = []
        for r in history.itertuples(index=False):
            f = scorer._observe_login(r)
            if r.visited_account:
                f |= scorer.sessions.update(r.user_id, r.pages_before_account, r.secs_to_account)
            rows.append(f | dict(success=r.success, visited_account=r.visited_account))
        train = pd.DataFrame(rows)
        scorer.login_model, scorer.session_model = fit_models(train[train.success], seed)
        return scorer

    @classmethod
    def bootstrap(cls, n_users: int = 500, seed: int = 7) -> "Scorer":
        """합성 데이터 앞 30일로 준비한 채점기. 실서비스라면 로그 저장소의 과거 로그로 fit()한다."""
        df, bad_ips = generate(n_users, seed)
        return cls.fit(df[df.ts < SPLIT], bad_ips, seed)

    def _observe_login(self, r) -> dict:
        score, hits = self.rules.update(r.ts, r.ip, r.user_id, r.success, r.ip_type)
        return self.features.update(r) | dict(rule_score=score, rule_hits=hits)

    # ---- 실시간 호출 ----

    def login(self, event: dict) -> dict:
        """event: user_id, ip, ip_type, country, city, lat, lon, device_id, ua, success, ts(선택)."""
        ev = dict(event)
        ev["ts"] = pd.Timestamp(ev.get("ts") or pd.Timestamp.now())
        with self._lock:
            f = self._observe_login(SimpleNamespace(**ev))
        rec = ev | f | dict(action="none", session_score=float("nan"))
        rec["model_score"] = float(self.login_model.score(pd.DataFrame([rec]))[0])
        login_id = uuid.uuid4().hex
        with self._lock:
            self._logins[login_id] = rec
            while len(self._logins) > MAX_OPEN_LOGINS:
                self._logins.popitem(last=False)
        return self._judge(login_id, rec)

    def sensitive_action(self, login_id: str, action: str) -> dict:
        if action not in R.SENSITIVE_ACTIONS:
            raise ValueError(f"민감 행동이 아님: {action}")
        rec = self._get(login_id)
        rec["action"] = action
        return self._judge(login_id, rec)

    def account_page(self, login_id: str, pages_before: int, secs: float) -> dict:
        rec = self._get(login_id)
        if not rec["success"]:
            raise ValueError("실패한 로그인에는 세션이 없음")
        with self._lock:
            s = self.sessions.update(rec["user_id"], pages_before, secs)
        rec |= s | dict(pages_before_account=pages_before, secs_to_account=secs)
        rec["session_score"] = float(self.session_model.score(pd.DataFrame([rec]))[0])
        return self._judge(login_id, rec)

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
                    summary=template_summary(row))

