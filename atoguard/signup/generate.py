"""합성 회원가입 로그 생성기.

정상 가입에 봇 대량 가입과 프로모션 어뷰징(작업장)을 섞는다. 가입 뒤 웰컴 포인트를 언제 쓰는지도 붙인다.
  정상     하루 40건 남짓. 일부는 추천 코드를 쓰고, 소수 '인플루언서' 사용자의 코드는 정상적으로 많이 쓰인다.
  봇       캠페인마다 몇 시간 안에 수십~수백 건. 60%는 쉬운 봇(데이터센터 IP, 일회용 메일, 1~6초 입력,
           같은 이름+일련번호 메일). 40%는 어려운 봇(주거용 프록시로 IP를 돌리고 매번 다른 기기,
           사람 속도로 입력, 메일도 흔한 이름).
  작업장   사람이 며칠에 걸쳐 5~15개 계정을 같은 추천 코드로 만들고 웰컴 포인트를 바로 쓴다.
           70%는 휴대폰 2~3대를 돌려 쓰고, 30%는 에뮬레이터로 매번 다른 기기처럼 보인다(어려운 케이스).
웰컴 포인트를 받을 때 인증하는 휴대폰 번호(phone)도 붙인다(assign_phones).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from ..generate import DAYS, START

SURNAMES = ["kim", "lee", "park", "choi", "jung", "kang", "cho", "yoon", "jang", "lim", "han", "oh"]
GIVEN = ["minsu", "jiwoo", "seoyeon", "hyunwoo", "jihoon", "yuna", "doyun", "seojun", "hayoon", "minji",
         "junho", "sumin", "eunji", "taeyang", "jisoo", "woojin", "chaewon", "sungmin", "dahye", "jaehyun",
         "yerin", "donghyun", "soyeon", "kyungho", "hyejin", "sangwoo", "nayeon", "jinwoo", "subin", "youngho"]
MAIL = ["gmail.com", "naver.com", "daum.net", "kakao.com", "hanmail.net"]
MAIL_P = [0.35, 0.35, 0.1, 0.12, 0.08]
DISPOSABLE = ["tempmail.io", "mailinator.com", "10minutemail.net", "guerrillamail.com", "yopmail.com"]


def _ip(rng, prefix: str) -> str:
    return f"{prefix}.{rng.integers(0, 256)}.{rng.integers(0, 256)}.{rng.integers(1, 255)}"


def _name(rng) -> str:
    return f"{rng.choice(SURNAMES)}{rng.choice(GIVEN)}"


def _human_local(rng) -> str:
    local = _name(rng)
    r = rng.random()
    if r < 0.35:
        local += str(rng.integers(70, 100))  # 출생 연도
    elif r < 0.55:
        local += str(rng.integers(100, 10000))
    elif r < 0.65:
        local = local[:3] + "." + local[3:]
    return local


def _row(ts, sid, ip, ip_type, country, device, email, form_secs, inputs, ref, redeem_h, label, attack, hard=False):
    return dict(ts=ts, signup_id=sid, ip=ip, ip_type=ip_type, country=country, device_id=device,
                email=email, form_secs=form_secs, input_events=inputs, referral_code=ref,
                redeem_hours=redeem_h, label=label, attack_type=attack, hard=hard)


def _normal(rng):
    rows, codes = [], []
    influencers = [f"R{i:05d}" for i in range(3)]  # 코드를 널리 퍼뜨리는 정상 사용자
    n = 0
    for day in range(DAYS):
        for _ in range(rng.poisson(40)):
            hour = float(np.clip(rng.normal(15, 5), 0, 23.99))
            ts = START + pd.Timedelta(days=day, hours=hour)
            mobile = rng.random() < 0.7
            ip = _ip(rng, "223" if mobile else "211")
            device = f"nd{n:06d}"
            if codes and rng.random() < 0.02:  # 가족이 기기를 같이 씀
                device = rows[rng.integers(len(rows))]["device_id"]
            r = rng.random()
            ref = (rng.choice(influencers) if r < 0.08 else
                   rng.choice(codes) if r < 0.25 and codes else "")
            redeem = float(rng.exponential(72)) if rng.random() < 0.6 else np.nan
            secs = float(np.exp(rng.normal(np.log(45), 0.5)))
            rows.append(_row(ts, f"s{n:06d}", ip, "mobile" if mobile else "residential", "KR", device,
                             f"{_human_local(rng)}@{rng.choice(MAIL, p=MAIL_P)}", secs,
                             int(max(5, rng.normal(secs * 0.9, 8))), ref, redeem, 0, "normal"))
            codes.append(f"C{n:06d}")
            n += 1
    return rows, codes


def _bots(rng, start_id):
    rows, n = [], start_id
    for c in range(8):
        hard = rng.random() < 0.4
        t0 = START + pd.Timedelta(days=float(rng.uniform(1, DAYS - 1)))
        dur = rng.uniform(1, 4)  # 시간
        stem = _name(rng)
        ips = [_ip(rng, "45") for _ in range(rng.integers(5, 20))]
        devices = [f"bot{c}_{k}" for k in range(rng.integers(3, 10))]
        base = int(rng.integers(1000, 9000))
        for k in range(int(rng.integers(60, 300))):
            ts = t0 + pd.Timedelta(hours=float(rng.uniform(0, dur)))
            if hard:  # 주거용 프록시, 매번 다른 기기, 사람 속도, 흔한 이름 메일
                ip, ip_type, device = _ip(rng, str(rng.choice(["223", "211"]))), "residential", f"hb{c}_{k}"
                email = f"{_human_local(rng)}@{rng.choice(MAIL, p=MAIL_P)}"
                secs = float(rng.uniform(15, 60))
                inputs = int(max(5, rng.normal(secs * 0.8, 8)))
            else:
                ip, ip_type, device = rng.choice(ips), "datacenter", rng.choice(devices)
                domain = rng.choice(DISPOSABLE) if rng.random() < 0.5 else "gmail.com"
                email = f"{stem}{base + k}@{domain}"
                secs = float(rng.uniform(1, 6))
                inputs = int(rng.integers(0, 6))
            ref = f"BOT{c}" if rng.random() < 0.3 else ""
            redeem = float(rng.uniform(0, 1)) if rng.random() < 0.9 else np.nan
            rows.append(_row(ts, f"s{n:06d}", ip, ip_type, "KR", device, email, secs, inputs, ref,
                             redeem, 1, "bot", hard))
            n += 1
    return rows, n


def _farms(rng, start_id, codes):
    rows, n = [], start_id
    for f in range(12):
        hard = rng.random() < 0.3  # 에뮬레이터로 매번 다른 기기
        t0 = START + pd.Timedelta(days=float(rng.uniform(1, DAYS - 6)))
        ref = rng.choice(codes)  # 작업장 본 계정의 추천 코드
        phones = [f"farm{f}_{k}" for k in range(rng.integers(2, 4))]
        ips = [_ip(rng, "223") for _ in range(rng.integers(1, 4))]
        for k in range(int(rng.integers(5, 16))):
            ts = t0 + pd.Timedelta(days=float(rng.uniform(0, 5)), hours=float(rng.uniform(0, 4)))
            secs = float(rng.uniform(20, 60))
            rows.append(_row(ts, f"s{n:06d}", rng.choice(ips), "mobile", "KR",
                             f"emu{f}_{k}" if hard else rng.choice(phones),
                             f"{_human_local(rng)}@{rng.choice(MAIL, p=MAIL_P)}", secs,
                             int(max(5, rng.normal(secs * 0.8, 6))), ref,
                             float(rng.uniform(0, 2)) if rng.random() < 0.95 else np.nan, 1, "farm", hard))
            n += 1
    return rows


def _phone(rng, prefix: str = "010") -> str:
    return f"{prefix}-{rng.integers(1000, 10000)}-{rng.integers(1000, 10000)}"


def assign_phones(df: pd.DataFrame, seed: int) -> pd.Series:
    """웰컴 포인트를 받을 때 인증하는 휴대폰 번호. 다른 열의 난수를 바꾸지 않도록 따로 만든다.

      정상     사람마다 다른 010 번호. 0.5%는 인터넷 전화(070), 1%는 가족 등 다른 정상 가입자와 번호를 같이 씀
      봇       캠페인마다 유심 묶음(가입 수의 10~12%)을 돌려 쓰거나, 싸게 사는 인터넷 전화(070) 번호
               (쉬운 봇 60%, 어려운 봇 40%가 070)
      작업장   가진 휴대폰 2~3대의 번호를 돌려 씀(에뮬레이터로 기기를 바꿔도 문자 인증은 실제 폰으로 받음)
    """
    rng = np.random.default_rng(seed + 10_007)
    phones = pd.Series("", index=df.index, dtype=object)
    normal_seen: list[str] = []
    pools: dict[str, list[str]] = {}
    group_size = df.device_id.str.split("_").str[0].value_counts()
    for r in df.itertuples():
        i, dev = r.Index, r.device_id
        if r.attack_type == "normal":
            u = rng.random()
            if u < 0.005:
                ph = _phone(rng, "070")
            elif u < 0.015 and normal_seen:
                ph = normal_seen[rng.integers(len(normal_seen))]
            else:
                ph = _phone(rng)
            normal_seen.append(ph)
        elif r.attack_type == "bot":
            group = dev.split("_")[0]  # bot3 / hb3: 캠페인
            n = int(group_size[group])
            pool = pools.setdefault(group, [_phone(rng) for _ in range(max(3, n // (10 if r.hard else 8)))])
            ph = _phone(rng, "070") if rng.random() < (0.4 if r.hard else 0.6) else pool[rng.integers(len(pool))]
        else:  # farm
            group = "f" + dev.split("_")[0].lstrip("farmemu")  # farm5_1, emu5_9 → f5
            pool = pools.setdefault(group, [_phone(rng) for _ in range(int(rng.integers(2, 4)))])
            ph = pool[rng.integers(len(pool))]
        phones[i] = ph
    return phones


def generate(seed: int = 7) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rows, codes = _normal(rng)
    bots, n = _bots(rng, len(rows))
    rows += bots + _farms(rng, n, codes)
    df = pd.DataFrame(rows).sort_values("ts", kind="stable").reset_index(drop=True)
    return df.assign(phone=assign_phones(df, seed))
