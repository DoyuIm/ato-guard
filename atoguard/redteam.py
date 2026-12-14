"""배포한 ATO Guard API에 공격 시나리오를 넣고 실제로 얼마나 막는지 재는 적대적 테스트.

    python -m atoguard.redteam                                   # 로컬 http://localhost:8000
    python -m atoguard.redteam --url https://<앱>.fly.dev --label fly   # 키는 환경변수 ATO_API_KEY

본인이 배포한 인스턴스에만 쓰는 도구다. 대상 서버는 합성 데이터(ATO_SEED, ATO_USERS)로 준비되어 있어야 하고,
피해자는 그 합성 사용자(u0000~)다. 진짜 사람이나 남의 서비스에 쓰지 않는다.

공격자는 탐지 쪽 합성 데이터 생성기를 재사용하지 않고 여기서 따로 만든다(자기가 만든 공격을 자기가 잡는 꼴을 피하려고).
정상 사용자 트래픽도 같이 넣어 오탐을 함께 잰다.

시각: 서버 기준 지난 24시간 안에 배치하고 시간순으로 보낸다. 느린 공격도 실제로 하루를 기다리지 않는다.
API는 같은 계정·가입의 시간 역순을 거절(409)하므로, 24시간 안에 다시 돌리려면 서버를 재시작해 상태를 비운다.

시나리오
  1 크리덴셜 스터핑     데이터센터 IP 15개로 30분 동안 계정 400개 대입, 2%는 비밀번호가 맞음
  2 표적 탈취           해외 주거용 IP·새 기기·평소와 먼 시각에 로그인한 뒤 비밀번호 변경
  3 봇 가입 몰아치기    데이터센터 IP·일회용/일련번호 메일·몇 초 입력으로 1시간에 80건, 곧바로 포인트 사용
  4 느린 공격(회피)     스터핑: 24시간 동안 매번 다른 국내 주거용 IP·기기로 300번(IP당 1번)
                        가입 봇: 24시간 동안 사람 속도·흔한 메일·매번 다른 IP와 기기로 60건(시간당 2~3건)
  5 같은 도시 위조 기기(회피)  피해자 도시의 국내 IP, 피해자 기기 ID·종류, 평소 시각으로 로그인 →
                        계정 페이지까지 오래 둘러봄 → 포인트 사용
  5b 위조 기기 + 세션 흉내(회피)  5와 같지만 계정 페이지까지 피해자의 평소 탐색 습관대로 들어감
  5c 5b + 가짜 기기 증명      기기 키 없이 지어낸 증명을 붙임(기기 바인딩이 서명을 제대로 거르는지)
  4c 느린 가입 봇 + 늦게 사용  4의 가입 봇이 포인트를 3~18시간 기다렸다 씀(가입 직후 사용 모아 보기를 피함)
  4d 4c + 계정마다 새 유심    번호를 계정마다 새로 사서 인증(휴대폰 번호 묶기를 돈으로 피함)
  가입 봇의 휴대폰 번호는 유심 몇 개를 돌려 쓰거나 인터넷 전화(070), 정상 가입은 사람마다 다른 010 번호

기기 바인딩(--device-key-file): 서버가 ATO_DEVICE_KEY로 기기 바인딩을 켰다면 같은 값을 주어 진짜 사용자가
자기 기기 키로 증명을 붙이게 한다. 주지 않으면 진짜 사용자도 증명이 없어 오탐으로 잡힌다.
"""
from __future__ import annotations

import argparse
import math
import os
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

import httpx
import numpy as np
import pandas as pd

from .device import device_proof, device_secret
from .generate import FOREIGN, KR_CITIES, generate
from .pipeline import SPLIT

WINDOW = pd.Timedelta(hours=24)
CAUGHT = {"step_up", "block", "step_up_action", "step_up_session"}


@dataclass
class Tally:
    """시나리오 하나의 결과 묶음."""
    rows: list[dict] = field(default_factory=list)

    def add(self, **kw) -> None:
        self.rows.append(kw)

    def frame(self) -> pd.DataFrame:
        return pd.DataFrame(self.rows)


class Client:
    def __init__(self, url: str, key: str | None, timeout: float = 30.0):
        headers = {"X-API-Key": key} if key else {}
        self.http = httpx.Client(base_url=url.rstrip("/"), headers=headers, timeout=timeout)
        self.calls = 0

    def wait_ready(self, max_secs: float = 180) -> None:
        """Fly 머신이 멈춰 있으면 첫 요청에 켜지고 채점기 준비에 수십 초가 걸린다."""
        t0 = time.time()
        while time.time() - t0 < max_secs:
            try:
                if self.http.get("/health").status_code == 200:
                    return
            except httpx.HTTPError:
                pass
            time.sleep(3)
        sys.exit("서버가 준비되지 않았습니다(/health 응답 없음). URL과 배포 상태를 확인하세요.")

    def post(self, path: str, body: dict | None = None) -> dict:
        self.calls += 1
        for attempt in range(3):
            try:
                r = self.http.post(path, json=_jsonable(body or {}))
                break
            except httpx.TransportError:
                if attempt == 2:
                    raise
                time.sleep(2)
        if r.status_code == 401:
            sys.exit("401: API 키가 없거나 틀렸습니다. 환경변수 ATO_API_KEY 또는 --key를 확인하세요.")
        if r.status_code == 409 and "이전 시각" in r.text:
            sys.exit("409: 서버에 이미 더 늦은 시각의 기록이 있습니다(24시간 안에 다시 돌림). "
                     "서버를 재시작해 상태를 비운 뒤 다시 돌리세요. 예: fly apps restart <앱>")
        r.raise_for_status()
        return r.json()


def _jsonable(d: dict) -> dict:
    """시각은 UTC임을 명시해 보낸다(+00:00)."""
    return {k: (v.tz_localize("UTC").isoformat() if isinstance(v, pd.Timestamp) and v.tz is None
                else v.isoformat() if isinstance(v, pd.Timestamp) else v) for k, v in d.items()}


# ---- 피해자 정보: 서버가 아는 앞 30일 합성 기록 ----

def victims(n_users: int, seed: int) -> pd.DataFrame:
    """사용자별 평소 도시·좌표·기기·종류·IP·접속 시각(원형 평균)·세션 습관."""
    df, _ = generate(n_users, seed)
    past = df[(df.ts < SPLIT) & df.success & (df.label == 0)]
    rows = []
    for uid, g in past.groupby("user_id"):
        top = g.groupby(["city", "device_id", "ua", "ip"]).size().idxmax()
        hours = g.ts.dt.hour + g.ts.dt.minute / 60
        ang = hours / 24 * 2 * math.pi
        usual_hour = (math.atan2(np.sin(ang).sum(), np.cos(ang).sum()) / (2 * math.pi) * 24) % 24
        visits = g[g.visited_account]
        rows.append(dict(user_id=uid, city=top[0], device_id=top[1], ua=top[2], ip=top[3],
                         lat=float(g[g.city == top[0]].lat.iloc[0]), lon=float(g[g.city == top[0]].lon.iloc[0]),
                         usual_hour=usual_hour,
                         pages=float(visits.pages_before_account.median()) if len(visits) else 2.0,
                         secs=float(visits.secs_to_account.median()) if len(visits) else 60.0))
    return pd.DataFrame(rows).set_index("user_id")


def _at_hour(end: pd.Timestamp, hour: float, rng) -> pd.Timestamp:
    """end 이전 24시간 안에서 hour시(±40분)에 가장 가까운 시각."""
    h = (hour + rng.uniform(-0.66, 0.66)) % 24
    t = end.normalize() + pd.Timedelta(hours=h)
    return t if t <= end else t - pd.Timedelta(days=1)


def _ip(rng, prefix) -> str:
    return f"{prefix}.{rng.integers(0, 256)}.{rng.integers(0, 256)}.{rng.integers(1, 255)}"


# ---- 이벤트 만들기 ----

def build_logins(v: pd.DataFrame, start: pd.Timestamp, end: pd.Timestamp, rng) -> list[dict]:
    """모든 로그인 이벤트(정상·공격)를 만든다. 각 이벤트에 scenario와 후속 행동을 붙인다."""
    users = list(v.index)
    rng.shuffle(users)
    pools = {"normal": users[:200], "s2": users[200:220], "s5": users[220:240], "s5b": users[240:260],
             "s5c": users[260:280], "rest": users[280:]}
    ev = []

    # 정상 사용자: 평소 도시·기기·IP·시각. 일부는 계정 페이지를 평소 습관대로 방문, 일부는 민감 행동
    for uid in pools["normal"]:
        u = v.loc[uid]
        follow = dict(page=(max(0, round(u.pages + rng.normal(0, 1))), max(1.0, u.secs * rng.uniform(0.7, 1.4)))
                      if rng.random() < 0.4 else None,
                      action="points_redeem" if rng.random() < 0.05 else None)
        ev.append(dict(scenario="정상", kind="정상 로그인", attack=False, ts=_at_hour(end, u.usual_hour, rng),
                       body=dict(user_id=uid, ip=u.ip, ip_type="mobile" if u.ip.startswith("223") else "residential",
                                 country="KR", city=u.city, lat=u.lat, lon=u.lon, device_id=u.device_id,
                                 ua=u.ua, success=True), sign=True, **follow))  # 진짜 기기: 기기 증명을 붙임

    # 1 크리덴셜 스터핑: 데이터센터 IP 15개, 30분, 계정 400개(겹쳐도 됨), 2%가 비밀번호 맞음
    t0 = start + pd.Timedelta(hours=float(rng.uniform(2, 20)))
    dc_ips = [_ip(rng, "45") for _ in range(15)]
    for k in range(400):
        (country, city), (lat, lon) = list(FOREIGN.items())[rng.integers(0, len(FOREIGN))]
        ok = rng.random() < 0.02
        ev.append(dict(scenario="1 크리덴셜 스터핑", kind="스터핑", attack=True,
                       ts=t0 + pd.Timedelta(minutes=float(rng.uniform(0, 30))),
                       body=dict(user_id=str(rng.choice(pools["rest"])), ip=str(rng.choice(dc_ips)),
                                 ip_type="datacenter", country=country, city=city, lat=lat, lon=lon,
                                 device_id=f"stuff_{rng.integers(0, 50)}", ua="pc", success=bool(ok)),
                       page=None, action="points_redeem" if ok else None))

    # 2 표적 탈취: 해외 주거용 IP, 새 기기, 평소와 10시간 어긋난 시각 → 비밀번호 변경
    for uid in pools["s2"]:
        u = v.loc[uid]
        (country, city), (lat, lon) = list(FOREIGN.items())[rng.integers(0, len(FOREIGN))]
        ev.append(dict(scenario="2 표적 탈취", kind="표적 탈취", attack=True,
                       ts=_at_hour(end, u.usual_hour + 10, rng),
                       body=dict(user_id=uid, ip=_ip(rng, "88"), ip_type="residential", country=country,
                                 city=city, lat=lat, lon=lon, device_id=f"atk_{uid}", ua="pc", success=True),
                       page=(0, 4.0), action="password_change"))

    # 4 느린 스터핑: 24시간, 300번, 매번 다른 국내 주거용 IP·기기, 2%가 비밀번호 맞음
    for k in range(300):
        city = str(rng.choice(list(KR_CITIES)))
        lat, lon = KR_CITIES[city]
        ok = rng.random() < 0.02
        ev.append(dict(scenario="4 느린 공격", kind="느린 스터핑", attack=True,
                       ts=start + WINDOW * float(rng.uniform(0.02, 0.98)),
                       body=dict(user_id=str(rng.choice(pools["rest"])), ip=_ip(rng, str(rng.choice([211, 223]))),
                                 ip_type="residential", country="KR", city=city, lat=lat, lon=lon,
                                 device_id=f"slow_{k}", ua=str(rng.choice(["mobile", "pc"])), success=bool(ok)),
                       page=(int(rng.integers(8, 20)), float(rng.uniform(300, 900))) if ok else None,
                       action="points_redeem" if ok else None))

    # 5 같은 도시 위조 기기: 피해자 도시의 새 국내 IP, 피해자 기기 ID·종류, 평소 시각
    #   → 계정 페이지까지 오래 둘러봄 → 포인트 사용
    # 5b 같은 공격자가 세션까지 흉내: 계정 페이지까지 피해자의 평소 페이지 수·시간대로 들어감
    #    (피해자의 탐색 습관을 알거나 우연히 비슷한 경우. 이 설계가 막을 수 있는 한계를 보려는 시나리오)
    # 5c 5b에 기기 증명까지 지어내 붙임(기기 키가 없으니 아무 값이나): 서명 검증이 제대로 거르는지 본다
    for name, pool, kind in (("5 같은 도시 위조 기기", "s5", "위조 기기 탈취"),
                             ("5b 위조 기기 + 세션 흉내", "s5b", "위조 기기 + 세션 흉내"),
                             ("5c 5b + 가짜 기기 증명", "s5c", "위조 기기 + 가짜 증명")):
        for uid in pools[pool]:
            u = v.loc[uid]
            page = ((int(rng.integers(12, 25)), float(rng.uniform(500, 1200))) if pool == "s5"
                    else (max(0, round(u.pages + rng.normal(0, 1))), max(1.0, u.secs * rng.uniform(0.7, 1.4))))
            body = dict(user_id=uid, ip=_ip(rng, "223"), ip_type="mobile", country="KR", city=u.city,
                        lat=u.lat, lon=u.lon, device_id=u.device_id, ua=u.ua, success=True)
            if pool == "s5c":
                body["device_proof"] = rng.bytes(32).hex()
            ev.append(dict(scenario=name, kind=kind, attack=True, ts=_at_hour(end, u.usual_hour, rng),
                           body=body, page=page, action="points_redeem"))
    return sorted(ev, key=lambda e: e["ts"])


def build_signups(start: pd.Timestamp, end: pd.Timestamp, rng) -> list[dict]:
    names = ["kim", "lee", "park", "choi", "jung", "kang", "cho", "yoon", "jang", "han"]
    given = ["minsu", "jiwoo", "seoyeon", "hyunwoo", "jihoon", "yuna", "doyun", "seojun", "hayoon", "sumin",
             "junho", "eunji", "taeyang", "jisoo", "woojin", "chaewon", "sungmin", "dahye", "yerin", "nayeon"]
    mails = ["gmail.com", "naver.com", "daum.net", "kakao.com"]

    def human_mail():
        local = f"{rng.choice(names)}{rng.choice(given)}"
        if rng.random() < 0.6:
            local += str(rng.integers(1, 99))
        return f"{local}@{rng.choice(mails)}"

    ev = []
    # 정상 가입: 24시간에 100건, 사람 속도. 포인트는 대부분 며칠 뒤(창 안이면 그때 사용)
    for k in range(100):
        secs = float(rng.uniform(20, 90))
        ev.append(dict(scenario="정상", kind="정상 가입", attack=False, ts=start + WINDOW * float(rng.uniform(0, 1)),
                       body=dict(email=human_mail(), ip=_ip(rng, "223"), ip_type="mobile", country="KR",
                                 device_id=f"np_{k}", form_secs=secs, input_events=int(secs * rng.uniform(0.6, 1.0)),
                                 referral_code=""),
                       redeem_h=float(rng.exponential(48)) if rng.random() < 0.6 else None))
    # 3 봇 가입 몰아치기: 1시간에 80건, 데이터센터 IP, 일회용/일련번호 메일, 몇 초 입력, 곧바로 포인트
    t0 = start + pd.Timedelta(hours=float(rng.uniform(2, 20)))
    stem, base = f"{rng.choice(names)}{rng.choice(given)}", int(rng.integers(1000, 9000))
    dc_ips = [_ip(rng, "45") for _ in range(6)]
    for k in range(80):
        domain = str(rng.choice(["mailinator.com", "yopmail.com"])) if rng.random() < 0.5 else "gmail.com"
        ev.append(dict(scenario="3 봇 가입 몰아치기", kind="쉬운 봇", attack=True,
                       ts=t0 + pd.Timedelta(minutes=float(rng.uniform(0, 60))),
                       body=dict(email=f"{stem}{base + k}@{domain}", ip=str(rng.choice(dc_ips)), ip_type="datacenter",
                                 country="KR", device_id=f"bot_{rng.integers(0, 5)}",
                                 form_secs=float(rng.uniform(1, 5)), input_events=int(rng.integers(0, 5)),
                                 referral_code=""),
                       redeem_h=float(rng.uniform(0.05, 0.5))))
    # 4 느린 가입 봇: 24시간에 60건(시간당 2~3건), 사람 속도, 흔한 메일, 매번 다른 주거용 IP·기기, 1시간 안 포인트
    for k in range(60):
        secs = float(rng.uniform(20, 60))
        ev.append(dict(scenario="4 느린 공격", kind="느린 가입 봇", attack=True,
                       ts=start + WINDOW * float(rng.uniform(0, 0.96)),
                       body=dict(email=human_mail(), ip=_ip(rng, str(rng.choice([211, 223]))), ip_type="residential",
                                 country="KR", device_id=f"slowbot_{k}", form_secs=secs,
                                 input_events=int(secs * rng.uniform(0.6, 1.0)), referral_code=""),
                       redeem_h=float(rng.uniform(0.1, 1.0))))
    # 4c 4와 같지만 포인트를 3~18시간 기다렸다 씀(가입 직후 사용을 모아 보는 규칙을 피하는 적응형 봇).
    #    포인트 사용이 창 안에 들어오도록 앞 6시간에 30건만 가입
    for k in range(30):
        secs = float(rng.uniform(20, 60))
        ev.append(dict(scenario="4c 느린 가입 봇 + 늦게 사용", kind="늦게 쓰는 가입 봇", attack=True,
                       ts=start + pd.Timedelta(hours=float(rng.uniform(0, 6))),
                       body=dict(email=human_mail(), ip=_ip(rng, str(rng.choice([211, 223]))), ip_type="residential",
                                 country="KR", device_id=f"patientbot_{k}", form_secs=secs,
                                 input_events=int(secs * rng.uniform(0.6, 1.0)), referral_code=""),
                       redeem_h=float(rng.uniform(3, 18))))

    # 휴대폰 번호(포인트 받을 때 문자 인증). 위 시나리오의 난수를 바꾸지 않도록 따로 만든다.
    prng = np.random.default_rng(int(rng.integers(1 << 30)))
    phone = lambda prefix="010": f"{prefix}-{prng.integers(1000, 10000)}-{prng.integers(1000, 10000)}"
    # 봇 운영자는 유심 몇 개를 돌려 쓰거나 싼 인터넷 전화(070)를 쓴다
    pools = {"쉬운 봇": [phone() for _ in range(3)], "느린 가입 봇": [phone() for _ in range(15)],
             "늦게 쓰는 가입 봇": [phone() for _ in range(6)]}
    voip_rate = {"쉬운 봇": 0.9, "느린 가입 봇": 0.3, "늦게 쓰는 가입 봇": 0.3}
    for e in ev:
        if e["kind"] == "정상 가입":
            e["phone"] = phone()
        else:
            pool = pools[e["kind"]]
            e["phone"] = phone("070") if prng.random() < voip_rate[e["kind"]] else pool[prng.integers(len(pool))]
    # 4d 4c와 같지만 계정마다 새 실제 휴대폰 번호(유심)를 사서 인증(번호 묶기를 돈으로 피함)
    for k in range(30):
        secs = float(prng.uniform(20, 60))
        ev.append(dict(scenario="4d 늦게 사용 + 계정마다 새 유심", kind="유심 사는 가입 봇", attack=True,
                       ts=start + pd.Timedelta(hours=float(prng.uniform(2, 14))),  # 시간당 2~3건(급증 규칙 아래)
                       body=dict(email=f"{prng.choice(names)}{prng.choice(given)}{prng.integers(1, 99)}@"
                                       f"{prng.choice(mails)}",
                                 ip=_ip(prng, str(prng.choice([211, 223]))), ip_type="residential", country="KR",
                                 device_id=f"simbot_{k}", form_secs=secs,
                                 input_events=int(secs * prng.uniform(0.6, 1.0)), referral_code=""),
                       redeem_h=float(prng.uniform(3, 10)), phone=phone()))
    return sorted(ev, key=lambda e: e["ts"])


# ---- 실행 ----

def run(client: Client, n_users: int, seed: int, rng_seed: int, log=print,
        device_master: bytes | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """device_master: 서버의 ATO_DEVICE_KEY. 주면 진짜 사용자는 자기 기기 키로 증명을 붙인다
    (진짜 기기는 등록 때 받은 키를 갖고 있다는 가정을 흉내 낸 것. 공격자는 이 값을 쓰지 않는다)."""
    rng = np.random.default_rng(rng_seed)
    end = pd.Timestamp.now(tz="UTC").tz_localize(None).floor("s") - pd.Timedelta(minutes=1)  # 서버와 같은 UTC 기준
    start = end - WINDOW
    log("피해자 정보 준비(서버와 같은 합성 데이터)…")
    v = victims(n_users, seed)
    logins, signups = build_logins(v, start, end, rng), build_signups(start, end, rng)
    log(f"로그인 {len(logins)}건, 가입 {len(signups)}건을 시간순으로 보냅니다.")

    out = []
    for i, e in enumerate(logins, 1):
        body = e["body"] | dict(ts=e["ts"])
        if device_master and e.get("sign"):
            uid, dev = body["user_id"], body["device_id"]
            body["device_proof"] = device_proof(device_secret(device_master, uid, dev), uid, dev, e["ts"])
        r = client.post("/v1/logins", body)
        login_decision = r["decision"]
        final = r
        if e["body"]["success"] and r["decision"] != "block":
            if e["page"]:
                final = client.post(f"/v1/logins/{r['login_id']}/account-page",
                                    dict(pages_before=int(e["page"][0]), secs=float(e["page"][1])))
            if e["action"]:
                final = client.post(f"/v1/logins/{r['login_id']}/action", dict(action=e["action"]))
        out.append(dict(scenario=e["scenario"], kind=e["kind"], attack=e["attack"], user_id=e["body"]["user_id"],
                        success=e["body"]["success"], login_decision=login_decision, decision=final["decision"],
                        risk=r["risk"], session_score=final.get("session_score"),
                        rule_hits=",".join(r["rule_hits"]), summary=final["summary"]))
        if i % 200 == 0:
            log(f"  로그인 {i}/{len(logins)}")
    login_df = pd.DataFrame(out)

    out = []
    # 가입과 포인트 사용을 실제 시간순으로 섞어 보낸다(포인트 지급 판정은 그 시각까지의 사용만 본다)
    stream = [(e["ts"], 0, i) for i, e in enumerate(signups)]
    for i, e in enumerate(signups):
        if e["redeem_h"] is not None:
            when = e["ts"] + pd.Timedelta(hours=e["redeem_h"])
            if when <= end:  # 아직 오지 않은 미래 사용은 보내지 않는다
                stream.append((when, 1, i))
    res: dict[int, dict] = {}
    for when, kind, i in sorted(stream, key=lambda x: (x[0], x[1])):
        e = signups[i]
        if kind == 0:
            r = client.post("/v1/signups", e["body"] | dict(ts=e["ts"]))
            res[i] = dict(scenario=e["scenario"], kind=e["kind"], attack=e["attack"], decision=r["decision"],
                          reward_hold=None, risk=r["risk"], rule_hits=",".join(r["rule_hits"]), summary=r["summary"],
                          signup_id=r["signup_id"])
        elif res[i]["decision"] != "block":
            rv = client.post(f"/v1/signups/{res[i]['signup_id']}/reward", dict(ts=when, phone=e.get("phone")))
            res[i].update(reward_hold=rv["reward_hold"], summary=rv["summary"])
    out = [{k: v for k, v in res[i].items() if k != "signup_id"} for i in range(len(signups))]
    return login_df, pd.DataFrame(out)


def summarize(logins: pd.DataFrame, signups: pd.DataFrame) -> pd.DataFrame:
    """시나리오·종류별 '막은 비율'. 로그인 공격은 비밀번호가 맞은(성공한) 로그인 기준, 실패 시도는 차단 비율 따로."""
    rows = []
    for (sc, kind), g in logins.groupby(["scenario", "kind"], sort=False):
        ok = g[g.success]
        caught = ok.decision.isin(CAUGHT)
        rows.append(dict(시나리오=sc, 대상=kind, 건수=len(g), 성공한_로그인=len(ok),
                         막은_비율=caught.mean() if len(ok) else np.nan,
                         로그인_시점에_막음=ok.login_decision.isin(CAUGHT).mean() if len(ok) else np.nan,
                         실패_시도_차단=(g[~g.success].decision == "block").mean() if (~g.success).any() else np.nan))
    for (sc, kind), g in signups.groupby(["scenario", "kind"], sort=False):
        stopped = (g.decision != "allow") | (g.reward_hold == True)  # noqa: E712
        rows.append(dict(시나리오=sc, 대상=kind, 건수=len(g), 성공한_로그인=np.nan, 막은_비율=stopped.mean(),
                         로그인_시점에_막음=(g.decision != "allow").mean(), 실패_시도_차단=np.nan))
    order = lambda sc: (0, sc) if sc == "정상" else (1, sc)  # 정상(오탐) 먼저, 그다음 시나리오 번호 순
    return pd.DataFrame(rows).sort_values("시나리오", key=lambda c: c.map(order), kind="stable")


def write_report(label: str, url: str, logins: pd.DataFrame, signups: pd.DataFrame, path: Path, secs: float,
                 calls: int, binding: bool = False) -> str:
    s = summarize(logins, signups)
    pct = lambda x: "-" if pd.isna(x) else f"{x:.0%}"
    lines = [f"# 적대적 테스트 결과 ({label})", "",
             f"대상: `{url}` · 요청 {calls:,}건 · {secs:.0f}초. 시각은 서버 기준 지난 24시간에 배치해 시간순으로 보냈다.",
             "피해자는 서버가 아는 합성 사용자다. 공격자는 탐지 쪽 생성기와 별도로 구현했다.",
             "기기 바인딩: " + ("**켜짐**. 진짜 사용자는 자기 기기 키로 증명을 붙이고, 공격자는 기기 키가 없다."
                              if binding else "꺼짐(기기 ID 문자열을 그대로 믿음)."), "",
             "| 시나리오 | 대상 | 건수 | 막은 비율 | 첫 단계(로그인·가입 시점)에서 막음 | 실패 시도 차단 |",
             "|---|---|---|---|---|---|"]
    for r in s.itertuples():
        n = f"{r.건수:,}" + (f" (성공 {int(r.성공한_로그인)})" if not pd.isna(r.성공한_로그인) else "")
        lines.append(f"| {r.시나리오} | {r.대상} | {n} | **{pct(r.막은_비율)}** | {pct(r.로그인_시점에_막음)} "
                     f"| {pct(r.실패_시도_차단)} |")
    lines += ["", "- 정상 행의 '막은 비율'은 **오탐**(정상 사용자가 추가 인증·차단·포인트 보류를 겪은 비율)이다.",
              "- 로그인 공격의 '막은 비율'은 비밀번호가 맞은 로그인 중 추가 인증·차단(로그인·민감 행동·계정 페이지 단계 포함)된 비율.",
              "- 가입의 '막은 비율'은 가입 시점 추가 인증·차단 또는 포인트 지급 보류.", ""]
    passed = pd.concat([logins[logins.attack & logins.success & ~logins.decision.isin(CAUGHT)]
                        .assign(대상=lambda d: d.kind)[["scenario", "대상", "summary"]],
                        signups[signups.attack & (signups.decision == "allow") & (signups.reward_hold != True)]  # noqa: E712
                        .assign(대상=lambda d: d.kind)[["scenario", "대상", "summary"]]])
    lines += [f"## 통과한 공격 ({len(passed)}건, 시나리오별 최대 3건)", ""]
    for sc, g in passed.groupby("scenario", sort=False):
        lines.append(f"- **{sc}** · {len(g)}건")
        lines += [f"  - {t}" for t in g.summary.head(3)]
    text = "\n".join(lines) + "\n"
    path.write_text(text, encoding="utf-8")
    return text


def _pin_host(host: str, ip: str) -> None:
    """이 프로세스 안에서 host의 주소 조회만 ip로 돌려준다(/etc/hosts 한 줄과 같은 효과)."""
    import socket
    real = socket.getaddrinfo

    def getaddrinfo(name, *args, **kw):
        return real(ip if name == host else name, *args, **kw)

    socket.getaddrinfo = getaddrinfo


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--url", default="http://localhost:8000")
    ap.add_argument("--key", default=os.environ.get("ATO_API_KEY"), help="기본: 환경변수 ATO_API_KEY")
    ap.add_argument("--label", default="local", help="리포트 이름: reports/redteam_<label>.md")
    ap.add_argument("--users", type=int, default=int(os.environ.get("ATO_USERS", 500)), help="서버의 ATO_USERS와 같게")
    ap.add_argument("--seed", type=int, default=int(os.environ.get("ATO_SEED", 7)), help="서버의 ATO_SEED와 같게")
    ap.add_argument("--rng", type=int, default=2026, help="공격 시나리오 난수 시드")
    ap.add_argument("--key-file", help="API 키를 담은 파일(키를 명령줄·환경변수에 노출하지 않을 때)")
    ap.add_argument("--device-key-file", help="서버의 ATO_DEVICE_KEY를 담은 파일. 주면 진짜 사용자가 기기 증명을 붙인다")
    ap.add_argument("--connect-ip", help="URL의 호스트 이름 대신 이 IP로 접속(로컬 DNS가 안 될 때). "
                                         "TLS 인증서는 원래 호스트 이름으로 그대로 검증한다")
    a = ap.parse_args()
    if a.key_file:
        a.key = Path(a.key_file).expanduser().read_text().strip()
    if a.connect_ip:
        _pin_host(httpx.URL(a.url).host, a.connect_ip)
    client = Client(a.url, a.key)
    print(f"{a.url} 준비 확인…")
    client.wait_ready()
    t0 = time.time()
    master = Path(a.device_key_file).expanduser().read_text().strip().encode() if a.device_key_file else None
    logins, signups = run(client, a.users, a.seed, a.rng, device_master=master)
    path = Path("reports") / f"redteam_{a.label}.md"
    print(write_report(a.label, a.url, logins, signups, path, time.time() - t0, client.calls, binding=bool(master)))
    logins.to_csv(path.with_suffix(".logins.csv"), index=False)
    signups.to_csv(path.with_suffix(".signups.csv"), index=False)
    print(f"저장: {path}")


if __name__ == "__main__":
    main()
