"""실시간 점수 API.

    uvicorn atoguard.api:app        # http://127.0.0.1:8000/docs

시작할 때 합성 데이터 앞 30일로 채점기를 준비한다(ATO_USERS, ATO_SEED로 크기·시드 변경).
"""
from __future__ import annotations

import os
from contextlib import asynccontextmanager
from datetime import datetime
from typing import Literal

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from .service import Scorer


class LoginEvent(BaseModel):
    user_id: str
    ip: str
    ip_type: Literal["mobile", "residential", "datacenter"]
    country: str = Field(description="ISO 국가 코드, 예: KR")
    city: str
    lat: float
    lon: float
    device_id: str
    ua: Literal["mobile", "pc"]
    success: bool
    ts: datetime | None = Field(None, description="비우면 서버 현재 시각")


class SensitiveAction(BaseModel):
    action: Literal["password_change", "points_redeem", "contact_change"]


class AccountPage(BaseModel):
    pages_before: int = Field(ge=0, description="로그인 후 계정 페이지 전까지 본 페이지 수")
    secs: float = Field(ge=0, description="로그인부터 계정 페이지 진입까지 걸린 초")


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
        return app.state.scorer.login(ev.model_dump())

    @app.post("/v1/logins/{login_id}/action", response_model=Verdict)
    def action(login_id: str, body: SensitiveAction):
        return _call(app.state.scorer.sensitive_action, login_id, body.action)

    @app.post("/v1/logins/{login_id}/account-page", response_model=Verdict)
    def account_page(login_id: str, body: AccountPage):
        return _call(app.state.scorer.account_page, login_id, body.pages_before, body.secs)

    return app


app = create_app()
