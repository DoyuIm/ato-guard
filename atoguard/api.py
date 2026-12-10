"""실시간 점수 API: 로그인 계정 탈취와 회원가입 봇·어뷰징.

    uvicorn atoguard.api:app        # http://127.0.0.1:8000/docs

시작할 때 합성 데이터 앞 30일로 로그인·가입 채점기를 준비한다(ATO_USERS, ATO_SEED로 크기·시드 변경).
"""
from __future__ import annotations

import ipaddress
import os
from contextlib import asynccontextmanager
from datetime import datetime, timedelta
from typing import Literal

from fastapi import FastAPI, HTTPException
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
    if v is None:
        return None
    if v.tzinfo is not None:  # 내부 기록은 시간대 없는 서버 현지 시각
        v = v.astimezone().replace(tzinfo=None)
    if v > datetime.now() + MAX_CLOCK_SKEW:
        raise ValueError("미래 시각입니다")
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
    ts: datetime | None = Field(None, description="비우면 서버 현재 시각. 시간대가 있으면 서버 현지 시각으로 바꾼다")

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
    ts: datetime | None = Field(None, description="비우면 서버 현재 시각")

    @field_validator("ip")
    @classmethod
    def _ip(cls, v: str) -> str:
        return _check_ip(v)

    @field_validator("ts")
    @classmethod
    def _ts(cls, v: datetime | None) -> datetime | None:
        return _check_ts(v)


class Redeem(BaseModel):
    ts: datetime | None = Field(None, description="웰컴 포인트 사용 시각. 비우면 서버 현재 시각")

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
    summary: str


def create_app(scorer: Scorer | None = None, signup_scorer: SignupScorer | None = None) -> FastAPI:
    @asynccontextmanager
    async def lifespan(app: FastAPI):
        seed = int(os.environ.get("ATO_SEED", 7))
        app.state.scorer = scorer or Scorer.bootstrap(int(os.environ.get("ATO_USERS", 500)), seed)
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

    @app.post("/v1/logins", response_model=Verdict)
    def login(ev: LoginEvent):
        return _call(app.state.scorer.login, ev.model_dump())

    @app.post("/v1/logins/{login_id}/verified", response_model=Verdict)
    def verified(login_id: str):
        """추가 인증(OTP 등)을 통과했을 때 부른다. 이때 이 로그인의 기기·위치를 평소 패턴에 반영한다."""
        return _call(app.state.scorer.verified, login_id)

    @app.post("/v1/logins/{login_id}/action", response_model=Verdict)
    def action(login_id: str, body: SensitiveAction):
        return _call(app.state.scorer.sensitive_action, login_id, body.action)

    @app.post("/v1/logins/{login_id}/account-page", response_model=Verdict)
    def account_page(login_id: str, body: AccountPage):
        return _call(app.state.scorer.account_page, login_id, body.pages_before, body.secs)

    @app.post("/v1/signups", response_model=SignupVerdict)
    def signup(ev: SignupEvent):
        """가입 시점 판정: allow / verify(휴대폰·CAPTCHA) / block."""
        return _call(app.state.signups.signup, ev.model_dump(), what="signup_id")

    @app.post("/v1/signups/{signup_id}/reward", response_model=SignupVerdict)
    def reward(signup_id: str, body: Redeem | None = None):
        """웰컴 포인트를 쓰려는 순간. 가입 위험도가 중간 이상인데 가입 직후면 reward_hold=true(지급 보류)."""
        return _call(app.state.signups.reward, signup_id, body.ts if body else None, what="signup_id")

    return app


app = create_app()
