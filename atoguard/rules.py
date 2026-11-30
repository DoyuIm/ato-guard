"""1단계: 규칙 기반 탐지. 학습 없이 바로 적용할 수 있는 것들."""
from __future__ import annotations

from collections import defaultdict, deque

import pandas as pd

WINDOW = pd.Timedelta(minutes=10)
MAX_FAILS_PER_IP = 10        # 10분 안에 같은 IP에서 실패 10회
MAX_ACCOUNTS_PER_IP = 5      # 10분 안에 같은 IP가 계정 5개 이상 시도


STRONG = {"known_bad_ip", "ip_fail_burst", "ip_many_accounts"}


class RuleState:
    """IP별 최근 10분 기록을 들고 이벤트를 하나씩 판정한다. 배치와 실시간 API가 같이 쓴다."""

    def __init__(self, bad_ips: set[str]):
        self.bad_ips = bad_ips
        self.fails: dict[str, deque] = defaultdict(deque)
        self.accounts: dict[str, deque] = defaultdict(deque)

    def update(self, ts, ip, uid, ok, ip_type) -> tuple[float, str]:
        """(rule_score, rule_hits)를 돌려주고 기록에 이 이벤트를 더한다."""
        fails, accounts = self.fails[ip], self.accounts[ip]
        for q in (fails, accounts):
            while q and ts - q[0][0] > WINDOW:
                q.popleft()
        accounts.append((ts, uid))
        h = []
        if ip in self.bad_ips:
            h.append("known_bad_ip")
        if len(fails) >= MAX_FAILS_PER_IP:
            h.append("ip_fail_burst")
        if len({u for _, u in accounts}) >= MAX_ACCOUNTS_PER_IP:
            h.append("ip_many_accounts")
        if ip_type == "datacenter":
            h.append("datacenter_ip")
        if not ok:
            fails.append((ts, uid))
        return (1.0 if STRONG & set(h) else 0.7 if h else 0.0), ",".join(h)


def apply_rules(df: pd.DataFrame, bad_ips: set[str]) -> pd.DataFrame:
    """시간순 df에 rule_score(0~1)와 rule_hits(문자열)를 붙여 돌려준다.

    각 이벤트는 그 시점까지 본 로그만으로 판정한다(미래 정보 누수 없음).
    """
    state = RuleState(bad_ips)
    cols = ["ts", "ip", "user_id", "success", "ip_type"]
    out = [state.update(*r) for r in df[cols].itertuples(index=False)]
    return df.assign(rule_score=[o[0] for o in out], rule_hits=[o[1] for o in out])
