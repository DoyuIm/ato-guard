"""기기 바인딩: 기기 ID 문자열을 그대로 믿지 않고, 그 기기만 가진 키로 만든 증명을 확인한다.

클라이언트가 보내는 device_id는 공격자가 피해자 것을 그대로 베낄 수 있다(적대적 테스트 5b).
그래서 인증을 통과한 기기에 서버가 기기 키를 한 번 내려 주고(등록), 이후 그 기기는 로그인마다
기기 키로 서명한 증명을 함께 보낸다. 등록된 기기 ID인데 증명이 없거나 틀리면 위조로 의심한다.
실서비스의 패스키·앱 서명(기기 안 보안 영역의 키)과 같은 원리를 HMAC으로 흉내 낸 것이다.

기기 키는 저장하지 않고 서버 비밀값(ATO_DEVICE_KEY)에서 사용자·기기별로 만들어 낸다.
"""
from __future__ import annotations

import hashlib
import hmac

import pandas as pd


def device_secret(master: bytes, user_id: str, device_id: str) -> str:
    """서버 비밀값에서 이 사용자·기기의 키를 만든다. 등록할 때 그 기기에만 내려 준다."""
    return hmac.new(master, f"device|{user_id}|{device_id}".encode(), hashlib.sha256).hexdigest()


def canonical_ts(ts) -> str:
    """서명에 쓰는 시각 표기. UTC, 초 단위(서버와 클라이언트가 같은 문자열을 만들도록)."""
    t = pd.Timestamp(ts)
    if t.tz is not None:
        t = t.tz_convert("UTC").tz_localize(None)
    return t.floor("s").strftime("%Y-%m-%dT%H:%M:%S")


def device_proof(secret: str, user_id: str, device_id: str, ts) -> str:
    """기기가 로그인마다 보내는 증명. 시각을 넣어 같은 증명을 다시 쓸 수 없게 한다."""
    msg = f"login|{user_id}|{device_id}|{canonical_ts(ts)}".encode()
    return hmac.new(secret.encode(), msg, hashlib.sha256).hexdigest()


def proof_matches(master: bytes, user_id: str, device_id: str, ts, proof: str) -> bool:
    want = device_proof(device_secret(master, user_id, device_id), user_id, device_id, ts)
    return hmac.compare_digest(want, proof)
