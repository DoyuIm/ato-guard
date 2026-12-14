"""실시간 점수 API: 로그인 계정 탈취와 회원가입 봇·어뷰징.

    uvicorn atoguard.api:app        # http://127.0.0.1:8000/docs

시작할 때 합성 데이터 앞 30일로 로그인·가입 채점기를 준비한다(ATO_USERS, ATO_SEED로 크기·시드 변경).
"""
from __future__ import annotations

import hmac
import ipaddress
import logging
import os
from contextlib import asynccontextmanager
from datetime import datetime, timedelta, timezone
from typing import Literal

from fastapi import Depends, FastAPI, Header, HTTPException
from pydantic import BaseModel, Field, field_validator

from .service import Scorer
from .signup.service import SignupScorer


MAX_CLOCK_SKEW = timedelta(minutes=5)  # 이벤트 시각이 서버 시각보다 이만큼 넘게 미래면 거절


def _check_ip(v: str) -> str:
    try:
        return str(ipaddress.ip_address(v))
    except ValueError:
        raise ValueError("IP 주소 형식이 아닙니다") from None


def _check_ts(v: datetime | None) -> datetime | None:
    """모든 시각은 UTC로 다룬다. 시간대가 있으면 UTC로 바꾸고, 없으면 UTC로 본다.

    서버가 놓인 곳의 시간대로 해석하면 클라이언트와 서버의 시간대가 다를 때(예: 한국 PC, UTC 서버)
    시각이 몇 시간씩 밀려 '미래 시각'으로 거절되거나 접속 시각 특징이 틀어진다.
    """
    if v is None:
        return None
    if v.tzinfo is not None:
        v = v.astimezone(timezone.utc).replace(tzinfo=None)
    if v > datetime.now(timezone.utc).replace(tzinfo=None) + MAX_CLOCK_SKEW:
        raise ValueError("미래 시각입니다(시각은 UTC 기준)")
    return v


class LoginEvent(BaseModel):
    user_id: str = Field(min_length=1, max_length=64)
    ip: str = Field(description="IPv4 또는 IPv6 주소")
    ip_type: Literal["mobile", "residential", "datacenter"]
    country: str = Field(pattern=r"^[A-Z]{2}$", description="ISO 국가 코드 두 글자, 예: KR")
    city: str = Field(min_length=1, max_length=64)
    lat: float = Field(ge=-90, le=90)
    lon: float = Field(ge=-180, le=180)
    device_id: str = Field(min_length=1, max_length=128)
    ua: Literal["mobile", "pc"]
    success: bool
    ts: datetime | None = Field(None, description="UTC 기준. 시간대가 있으면 UTC로 바꾸고, 없으면 UTC로 본다. 비우면 지금")
    device_proof: str | None = Field(None, max_length=128,
                                     description="등록된 기기가 기기 키로 만든 증명(atoguard.device.device_proof). "
                                                 "보낼 때는 ts도 함께 보낸다")

    @field_validator("ip")
    @classmethod
    def _ip(cls, v: str) -> str:
        return _check_ip(v)

    @field_validator("ts")
    @classmethod
    def _ts(cls, v: datetime | None) -> datetime | None:
        return _check_ts(v)


class SensitiveAction(BaseModel):
    action: Literal["password_change", "points_redeem", "contact_change"]


class AccountPage(BaseModel):
    pages_before: int = Field(ge=0, le=10_000, description="로그인 후 계정 페이지 전까지 본 페이지 수")
    secs: float = Field(ge=0, le=86_400, description="로그인부터 계정 페이지 진입까지 걸린 초")


class Verdict(BaseModel):
    login_id: str
    decision: Literal["allow", "step_up", "block", "step_up_action", "step_up_session"]
    login_decision: str
    risk: float
    model_score: float
    session_score: float | None
    rule_hits: list[str]
    device_check: Literal["off", "new", "verified", "missing", "invalid"] = Field(
        description="기기 바인딩 결과. missing·invalid면 위조 의심으로 최소 추가 인증")
    device_secret: str | None = Field(
        None, description="기기가 등록된 순간에만 한 번 내려 주는 기기 키. 기기 안에 보관하고 이후 증명에 쓴다")
    summary: str


class SignupEvent(BaseModel):
    email: str = Field(pattern=r"^[^@\s]+@[^@\s]+\.[^@\s]+$", max_length=254)
    ip: str = Field(description="IPv4 또는 IPv6 주소")
    ip_type: Literal["mobile", "residential", "datacenter"]
    country: str = Field(pattern=r"^[A-Z]{2}$", description="ISO 국가 코드 두 글자, 예: KR")
    device_id: str = Field(min_length=1, max_length=128)
    form_secs: float = Field(ge=0, le=86_400, description="가입 양식 작성에 걸린 초")
    input_events: int = Field(ge=0, le=100_000, description="양식 작성 중 키 입력·클릭 수")
    referral_code: str = Field("", max_length=64, description="추천 코드(없으면 빈 값)")
    ts: datetime | None = Field(None, description="UTC 기준(시간대 없으면 UTC로 봄). 비우면 지금")

    @field_validator("ip")
    @classmethod
    def _ip(cls, v: str) -> str:
        return _check_ip(v)

    @field_validator("ts")
    @classmethod
    def _ts(cls, v: datetime | None) -> datetime | None:
        return _check_ts(v)


class Redeem(BaseModel):
    ts: datetime | None = Field(None, description="웰컴 포인트 사용 시각, UTC 기준. 비우면 지금")
    phone: str | None = Field(None, max_length=32,
                              description="문자로 인증한 휴대폰 번호(예: 010-1234-5678, +82 10 1234 5678). "
                                          "없거나 010이 아니거나 이미 신청에 쓰인 번호면 지급 보류. 서버는 HMAC 값만 저장")

    @field_validator("ts")
    @classmethod
    def _ts(cls, v: datetime | None) -> datetime | None:
        return _check_ts(v)


class SignupVerdict(BaseModel):
    signup_id: str
    decision: Literal["allow", "verify", "block"]
    risk: float
    model_score: float
    rule_hits: list[str]
    reward_hold: bool | None = Field(description="포인트 사용 판정 때만 값이 있음. true면 지급 보류·검토")
    redeem_hours: float | None
    phone_check: Literal["none", "mobile", "voip", "other"] | None = Field(
        None, description="포인트 사용 때 인증한 번호 종류. none은 인증 없음")
    phone_prior_claims: int | None = Field(None, description="그 번호로 앞서 웰컴 포인트를 신청한 횟수")
    summary: str


def create_app(scorer: Scorer | None = None, signup_scorer: SignupScorer | None = None,
               api_key: str | None = None) -> FastAPI:
    """api_key(없으면 환경변수 ATO_API_KEY)가 있으면 /v1/* 호출에 X-API-Key 헤더를 요구한다.

    /health는 호스트의 상태 확인용으로 열어 둔다. 키가 없으면 인증 없이 동작한다(로컬 개발 전용).
    """
    key = api_key if api_key is not None else os.environ.get("ATO_API_KEY", "")
    device_key = os.environ.get("ATO_DEVICE_KEY", "").encode() or None  # 있으면 기기 바인딩 사용
    if not key:
        logging.getLogger(__name__).warning(
            "ATO_API_KEY가 없어 인증 없이 동작합니다. 공개 배포 전에 반드시 설정하세요.")

    def require_key(x_api_key: str = Header("", description="ATO_API_KEY와 같은 값")):
        # 길이·내용과 상관없이 같은 시간에 비교한다(타이밍으로 키를 추측하지 못하게)
        if key and not hmac.compare_digest(x_api_key.encode(), key.encode()):
            raise HTTPException(401, "API 키가 없거나 틀렸습니다", headers={"WWW-Authenticate": "ApiKey"})

    auth = dict(dependencies=[Depends(require_key)])

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        seed = int(os.environ.get("ATO_SEED", 7))
        app.state.scorer = scorer or Scorer.bootstrap(int(os.environ.get("ATO_USERS", 500)), seed,
                                                      device_key=device_key)
        app.state.signups = signup_scorer or SignupScorer.bootstrap(seed)
        yield

    app = FastAPI(title="ATO Guard", lifespan=lifespan,
                  description="로그인 계정 탈취: 로그인 → 민감 행동 → 계정 페이지 진입. "
                              "회원가입 봇·어뷰징: 가입 → 웰컴 포인트 사용.")

    def _call(fn, *args, what="login_id"):
        try:
            return fn(*args)
        except KeyError:
            raise HTTPException(404, f"알 수 없는 {what}(오래되어 버려졌을 수 있음)")
        except ValueError as e:
            raise HTTPException(409, str(e))

    @app.get("/health")
    def health():
        return {"status": "ok"}

    @app.post("/v1/logins", response_model=Verdict, **auth)
    def login(ev: LoginEvent):
        return _call(app.state.scorer.login, ev.model_dump())

    @app.post("/v1/logins/{login_id}/verified", response_model=Verdict, **auth)
    def verified(login_id: str):
        """추가 인증(OTP 등)을 통과했을 때 부른다. 이때 이 로그인의 기기·위치를 평소 패턴에 반영한다."""
        return _call(app.state.scorer.verified, login_id)

    @app.post("/v1/logins/{login_id}/action", response_model=Verdict, **auth)
    def action(login_id: str, body: SensitiveAction):
        return _call(app.state.scorer.sensitive_action, login_id, body.action)

    @app.post("/v1/logins/{login_id}/account-page", response_model=Verdict, **auth)
    def account_page(login_id: str, body: AccountPage):
        return _call(app.state.scorer.account_page, login_id, body.pages_before, body.secs)

    @app.post("/v1/signups", response_model=SignupVerdict, **auth)
    def signup(ev: SignupEvent):
        """가입 시점 판정: allow / verify(휴대폰·CAPTCHA) / block."""
        return _call(app.state.signups.signup, ev.model_dump(), what="signup_id")

    @app.post("/v1/signups/{signup_id}/reward", response_model=SignupVerdict, **auth)
    def reward(signup_id: str, body: Redeem | None = None):
        """웰컴 포인트를 쓰려는 순간. 휴대폰 번호 하나당 한 번만 지급하고, 가입 직후 사용이 몰리거나
        가입 위험도가 중간 이상인데 가입 직후면 reward_hold=true(지급 보류)."""
        return _call(app.state.signups.reward, signup_id, body.ts if body else None,
                     body.phone if body else None, what="signup_id")

    return app


app = create_app()
