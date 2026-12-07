"""2단계 입력: 사용자별 '평소 패턴' 대비 이번 로그인이 얼마나 벗어났는지."""
from __future__ import annotations

import math
from collections import Counter, defaultdict, deque

import pandas as pd

FEATURES = ["new_device", "new_country", "new_city", "hour_dev", "speed_kmh_log",
            "is_datacenter", "ua_mismatch", "acct_fails_1h"]
# 로그인 이후 계정·결제 페이지에 들어가는 순간 보는 특징
SESSION_FEATURES = ["s_pages_before", "s_secs_log", "s_secs_vs_usual", "s_before_vs_usual"]
IMPOSSIBLE_KMH = 900  # 여객기보다 빠른 이동


def _km(a, b):
    lat1, lon1, lat2, lon2 = map(math.radians, (*a, *b))
    h = (math.sin((lat2 - lat1) / 2) ** 2
         + math.cos(lat1) * math.cos(lat2) * math.sin((lon2 - lon1) / 2) ** 2)
    return 12742 * math.asin(math.sqrt(h))


def _hour_gap(h, hours):
    """평소 접속 시각들과의 원형 거리(시간). 23시와 1시는 2시간 차이."""
    mean = math.atan2(sum(math.sin(x / 24 * 2 * math.pi) for x in hours),
                      sum(math.cos(x / 24 * 2 * math.pi) for x in hours))
    d = abs(h - (mean / (2 * math.pi) * 24) % 24)
    return min(d, 24 - d)


class _History:
    def __init__(self):
        self.devices, self.countries, self.cities = set(), set(), set()
        self.hours: deque = deque(maxlen=50)
        self.uas: Counter = Counter()
        self.last = None  # (ts, (lat, lon)) 마지막으로 학습한 성공 로그인
        self.last_seen = None  # 마지막 시도 시각(성공·실패, 학습 여부 무관)
        self.fails: deque = deque()


class FeatureState:
    """사용자별 평소 패턴을 들고 로그인 이벤트를 하나씩 처리한다. 배치와 실시간 API가 같이 쓴다.

    기록은 성공한 로그인으로만 쌓는다. 실패 시도는 계정 실패 횟수에만 반영한다.
    배치는 update()로 모든 성공 로그인을 바로 반영한다(섀도 모드: 실제로 막지 않으므로).
    실시간 API는 features()로 판정한 뒤 통과한 로그인만 learn()한다. 차단된 공격자의 기기·국가가
    '평소 패턴'이 되어 재시도가 통과하는 것을 막기 위해서다.
    """

    def __init__(self):
        self.hist: dict[str, _History] = defaultdict(_History)

    def features(self, r) -> dict:
        """r: ts, user_id, lat, lon, device_id, country, city, ip_type, ua, success 속성을 가진 이벤트.

        기록은 바꾸지 않는다. 반영은 learn()/record_attempt()로 따로 한다.
        """
        h = self.hist[r.user_id]
        hour = r.ts.hour + r.ts.minute / 60
        has_hist = bool(h.hours)
        speed = 0.0
        if h.last is not None:
            hrs = max((r.ts - h.last[0]).total_seconds() / 3600, 1 / 60)
            speed = _km(h.last[1], (r.lat, r.lon)) / hrs
        return dict(
            new_device=int(r.device_id not in h.devices),
            new_country=int(has_hist and r.country not in h.countries),
            new_city=int(has_hist and r.city not in h.cities),
            hour_dev=_hour_gap(hour, h.hours) if has_hist else 0.0,
            speed_kmh=speed,
            speed_kmh_log=math.log1p(speed),
            is_datacenter=int(r.ip_type == "datacenter"),
            ua_mismatch=int(has_hist and r.ua != h.uas.most_common(1)[0][0]),
            acct_fails_1h=sum(r.ts - t <= pd.Timedelta(hours=1) for t in h.fails),
        )

    def last_seen(self, user_id):
        """이 사용자의 마지막 시도 시각(성공·실패 모두). 기록이 없으면 None."""
        h = self.hist.get(user_id)
        return h.last_seen if h else None

    def record_attempt(self, r) -> None:
        """평소 패턴은 건드리지 않고 시도 자체만 남긴다: 실패 횟수와 마지막 시도 시각."""
        h = self.hist[r.user_id]
        while h.fails and r.ts - h.fails[0] > pd.Timedelta(hours=1):
            h.fails.popleft()
        if not r.success:
            h.fails.append(r.ts)
        if h.last_seen is None or r.ts > h.last_seen:
            h.last_seen = r.ts

    def learn(self, r) -> None:
        """성공한 로그인을 사용자의 평소 패턴(기기·국가·도시·시각·위치)에 더한다."""
        h = self.hist[r.user_id]
        h.devices.add(r.device_id)
        h.countries.add(r.country)
        h.cities.add(r.city)
        h.hours.append(r.ts.hour + r.ts.minute / 60)
        h.uas[r.ua] += 1
        if h.last is None or r.ts >= h.last[0]:
            h.last = (r.ts, (r.lat, r.lon))

    def update(self, r) -> dict:
        """배치(섀도 모드)용: 특징을 만들고 판정과 상관없이 바로 반영한다."""
        f = self.features(r)
        self.record_attempt(r)
        if r.success:
            self.learn(r)
        return f


class SessionState:
    """사용자별 과거 세션(계정 페이지까지 걸린 시간·페이지 수)을 들고 세션 특징을 만든다.

    '평소'는 과거 세션 값의 중앙값이다. 과거 기록이 없으면 평소 대비 값은 0으로 둔다.
    """

    def __init__(self):
        self.hist: dict[str, list[tuple[float, float]]] = defaultdict(list)

    def features(self, user_id, pages_before, secs) -> dict:
        """기록은 바꾸지 않는다. 반영은 learn()으로 따로 한다."""
        past = self.hist[user_id]
        secs_log = math.log1p(secs)
        if past:
            usual_secs = sorted(s for s, _ in past)[len(past) // 2]
            usual_before = sorted(b for _, b in past)[len(past) // 2]
            secs_vs, before_vs = secs_log - usual_secs, pages_before - usual_before
        else:
            secs_vs = before_vs = 0.0
        return dict(s_pages_before=float(pages_before), s_secs_log=secs_log,
                    s_secs_vs_usual=secs_vs, s_before_vs_usual=float(before_vs))

    def learn(self, user_id, pages_before, secs) -> None:
        self.hist[user_id].append((math.log1p(secs), float(pages_before)))

    def update(self, user_id, pages_before, secs) -> dict:
        """배치(섀도 모드)용: 특징을 만들고 바로 반영한다."""
        f = self.features(user_id, pages_before, secs)
        self.learn(user_id, pages_before, secs)
        return f


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    """시간순 df에 FEATURES와 speed_kmh 열을 붙인다. 과거 로그인만 참고한다."""
    state = FeatureState()
    out = [state.update(r) for r in df.itertuples(index=False)]
    return pd.concat([df, pd.DataFrame(out, index=df.index)], axis=1)


def build_session_features(df: pd.DataFrame) -> pd.DataFrame:
    """계정 페이지 방문 시점의 세션 특징을 붙인다. 방문하지 않은 행은 NaN."""
    state = SessionState()
    out = [state.update(r.user_id, r.pages_before_account, r.secs_to_account)
           if r.visited_account else dict.fromkeys(SESSION_FEATURES, float("nan"))
           for r in df.itertuples(index=False)]
    return pd.concat([df, pd.DataFrame(out, index=df.index)], axis=1)
