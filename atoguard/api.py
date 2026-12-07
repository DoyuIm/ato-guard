"""실시간 점수 API.

    uvicorn atoguard.api:app        # http://127.0.0.1:8000/docs

시작할 때 합성 데이터 앞 30일로 채점기를 준비한다(ATO_USERS, ATO_SEED로 크기·시드 변경).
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


MAX_CLOCK_SKEW = timedelta(minutes=5)  # 이벤트 시각이 서버 시각보다 이만큼 넘게 미래면 거절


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
        try:
            return str(ipaddress.ip_address(v))
        except ValueError:
            raise ValueError("IP 주소 형식이 아닙니다") from None

    @field_validator("ts")
    @classmethod
    def _ts(cls, v: datetime | None) -> datetime | None:
        if v is None:
            return None
        if v.tzinfo is not None:  # 내부 기록은 시간대 없는 서버 현지 시각
            v = v.astimezone().replace(tzinfo=None)
        if v > datetime.now() + MAX_CLOCK_SKEW:
            raise ValueError("미래 시각입니다")
        return v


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


def create_app(scorer: Scorer | None = None) -> FastAPI:
    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.scorer = scorer or Scorer.bootstrap(int(os.environ.get("ATO_USERS", 500)),
                                                      int(os.environ.get("ATO_SEED", 7)))
        yield

    app = FastAPI(title="ATO Guard", lifespan=lifespan,
                  description="로그인 계정 탈취 실시간 판정: 로그인 → 민감 행동 → 계정 페이지 진입")

    def _call(fn, *args):
        try:
            return fn(*args)
        except KeyError:
            raise HTTPException(404, "알 수 없는 login_id(오래되어 버려졌을 수 있음)")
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

    return app


app = create_app()
