"""ATO Guard 운영 대시보드.

    .venv/bin/streamlit run dashboard.py
"""
from __future__ import annotations

from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st

from atoguard import risk as R
from atoguard.dashboard_data import (DECISION_KO, SIGNUP_KO, attack_breakdown, daily_alerts,
                                     demo_presets, hard_bot_campaign, missed_attacks, review_queue,
                                     signup_breakdown, signup_presets, signup_review, usual_session)
from atoguard.device import device_proof, device_secret
from atoguard.generate import generate
from atoguard.pipeline import evaluate, run
from atoguard.service import Scorer
from atoguard.signup import detect as SD
from atoguard.signup.generate import generate as generate_signups
from atoguard.signup.service import SignupScorer

st.set_page_config(page_title="ATO Guard", layout="wide")

COLORS = {"추가 인증": "#e8890c", "민감 행동 전 인증": "#c9a227", "세션 2차 인증": "#7b5cc4",
          "차단": "#d1453b", "통과": "#9aa0a6"}


DEMO_DEVICE_KEY = b"dashboard-demo-only"
DEVICE_CHECK_KO = {"off": "바인딩 안 씀", "new": "처음 보는 기기(등록 전)", "verified": "기기 증명 확인",
                   "missing": "증명 없음(위조 의심)", "invalid": "증명 틀림(위조 의심)"}


@st.cache_data(show_spinner="합성 로그 생성·학습 중(약 15초)…")
def scored(seed: int, nav_habit: bool) -> pd.DataFrame:
    return run(seed=seed, nav_habit=nav_habit)


@st.cache_data(show_spinner=False)
def raw(seed: int) -> pd.DataFrame:
    return generate(seed=seed)[0]


@st.cache_data(show_spinner="합성 가입 로그 판정 중…")
def signups_scored(seed: int) -> pd.DataFrame:
    return SD.run(seed)


@st.cache_data(show_spinner=False)
def signups_raw(seed: int) -> pd.DataFrame:
    return generate_signups(seed)


@st.cache_resource(show_spinner="가입 채점기 준비 중…")
def signup_scorer(seed: int) -> SignupScorer:
    return SignupScorer.bootstrap(seed)


@st.cache_resource(show_spinner="실시간 채점기 준비 중…")
def scorer(seed: int) -> Scorer:
    # 체험용 기기 바인딩. 진짜 서비스의 ATO_DEVICE_KEY가 아니라 화면 시연에만 쓰는 고정값이다.
    return Scorer.bootstrap(seed=seed, device_key=DEMO_DEVICE_KEY)


# ---- 사이드바: 데이터와 임계값 ----
def _clear_demos():
    """시드가 바뀌면 이전 시드로 낸 체험 결과를 지운다."""
    for k in ("verdict", "session_verdict", "demo", "s_verdict", "s_reward", "s_demo"):
        st.session_state.pop(k, None)


with st.sidebar:
    st.header("설정")
    seed = st.selectbox("시드", [7, 11, 23, 42, 99], help="합성 데이터 난수 시드", on_change=_clear_demos)
    nav_habit = st.toggle("사용자 탐색 습관 있음", True,
                          help="끄면 세션 확인이 기대는 가정(사용자마다 탐색 습관이 일정)을 없앤 데이터")
    st.subheader("임계값")
    DEFAULTS = {"t_login": R.STEP_UP, "t_session": R.SESSION_STEP_UP, "t_sensitive": R.SENSITIVE_STEP_UP}
    for k, v in DEFAULTS.items():
        st.session_state.setdefault(k, v)
    step_up = st.slider("로그인 추가 인증", 0.90, 0.995, step=0.005, format="%.3f", key="t_login")
    session_step_up = st.slider("세션 2차 인증", 0.80, 0.99, step=0.01, format="%.2f", key="t_session")
    sensitive = st.slider("민감 행동 전 인증", 0.70, 0.95, step=0.01, format="%.2f", key="t_sensitive")
    st.caption(f"차단은 {R.BLOCK} 이상 + 규칙이나 불가능한 이동 근거가 있을 때만(고정).")
    st.button("운영값으로 되돌리기", on_click=lambda: st.session_state.update(DEFAULTS))

base = scored(seed, nav_habit)
df = R.decide(base, step_up=step_up, session_step_up=session_step_up, sensitive_step_up=sensitive)
res, ref = evaluate(df), evaluate(R.decide(base))
changed = (step_up, session_step_up, sensitive) != (R.STEP_UP, R.SESSION_STEP_UP, R.SENSITIVE_STEP_UP)

st.title("ATO Guard · 섀도 모드 대시보드")
st.caption("합성 로그인 로그(사용자 500명, 60일) 중 뒤 30일. 실제 차단 없이 판정만 기록한 결과입니다."
           + (" 임계값을 바꿔서 운영값 대비 변화를 함께 보여 줍니다." if changed else ""))

c = st.columns(4)
for col, key, label, inverse in (
        (c[0], "attack_caught_rate", "공격 탐지율", False),
        (c[1], "ato_success_caught", "표적 탈취 탐지율", False),
        (c[2], "normal_step_up_rate", "정상 로그인 추가 인증(오탐)", True),
        (c[3], "normal_block_rate", "정상 로그인 차단", True)):
    delta = (res[key] - ref[key]) * 100
    col.metric(label, f"{res[key]:.2%}" if key == "normal_block_rate" else f"{res[key]:.1%}", f"{delta:+.1f}%p" if changed else None,
               delta_color="inverse" if inverse else "normal")
st.caption(f"성공한 공격 로그인 {res['attack_logins']}건 · 정상 로그인 {res['normal_logins']:,}건 · "
           f"스터핑 시도 {res['stuffing_attempts']:,}건 중 {res['stuffing_blocked_rate']:.1%} 차단")

tab_overview, tab_queue, tab_missed, tab_sweep, tab_live, tab_signup = st.tabs(
    ["개요", "검토 큐", "놓친 공격", "임계값 근거", "실시간 체험", "회원가입"])

with tab_overview:
    left, right = st.columns([3, 2])
    with left:
        st.subheader("일별 추가 인증·차단 건수 (성공 로그인)")
        d = daily_alerts(df)
        st.altair_chart(
            alt.Chart(d).mark_bar().encode(
                x=alt.X("day:T", title=None, axis=alt.Axis(format="%m/%d")),
                y=alt.Y("sum(건수):Q", title="건수"),
                color=alt.Color("판정:N", scale=alt.Scale(domain=list(COLORS), range=list(COLORS.values())),
                                legend=alt.Legend(orient="bottom", title=None, labelLimit=200)),
                tooltip=["day:T", "who:N", "판정:N", "건수:Q"],
            ).facet(row=alt.Row("who:N", title=None, sort=["정상", "공격"])).resolve_scale(y="independent"),
            width="stretch")
        st.caption("정상 쪽 막대가 운영 부하(사용자가 겪는 추가 인증)입니다.")
    with right:
        st.subheader("공격 유형별 판정")
        st.dataframe(attack_breakdown(df), width="stretch")
        st.caption("로그인에 성공한 공격만 셉니다. '통과'가 놓친 공격입니다.")

with tab_queue:
    st.subheader("운영자 검토 큐")
    q1, q2 = st.columns([3, 1])
    picked = q1.multiselect("판정", [k for k in DECISION_KO if k != "allow"],
                            format_func=DECISION_KO.get)
    success_only = q2.toggle("성공한 로그인만", True, help="끄면 스터핑 실패 시도까지 모두 보입니다")
    q = review_queue(df, picked, success_only)
    st.caption(f"{len(q):,}건 · 위험도 높은 순 · '정답(합성)'은 평가용이고 실서비스에는 없는 열입니다.")
    st.dataframe(q, width="stretch", hide_index=True, height=480,
                 column_config={"시각": st.column_config.DatetimeColumn(format="MM/DD HH:mm"),
                                "위험도": st.column_config.NumberColumn(format="%.4f"),
                                "근거": st.column_config.TextColumn(width="large")})

with tab_missed:
    st.subheader("놓친 공격")
    m = missed_attacks(df)
    if m.empty:
        st.success("이 설정에서는 놓친 공격이 없습니다.")
    else:
        st.write(f"로그인에 성공했는데 끝까지 통과한 공격 {len(m)}건입니다. "
                 f"로그인 위험도는 {step_up:.3f} 미만, 세션 점수는 {session_step_up:.2f} 미만이었습니다.")
        st.dataframe(m, width="stretch", hide_index=True,
                     column_config={"시각": st.column_config.DatetimeColumn(format="MM/DD HH:mm"),
                                    "로그인 위험도": st.column_config.NumberColumn(format="%.4f"),
                                    "세션 점수": st.column_config.NumberColumn(format="%.4f")})
        st.caption("대부분 피해자와 같은 도시의 국내 IP에 기기 지문까지 위조한 경우입니다. "
                   "세션 점수가 낮으면 피해자의 평소 탐색 습관까지 흉내 낸 경우입니다.")

with tab_sweep:
    st.subheader("임계값별 탐지율·오탐 (시드 5개)")
    path = Path(__file__).parent / "reports" / "threshold_sweep.csv"
    if not path.exists():
        st.info("먼저 `python -m atoguard.sweep --rerun`을 실행하세요.")
    else:
        sw = pd.read_csv(path)
        which = st.radio("스윕", ["login", "session"], horizontal=True,
                         format_func={"login": "로그인 임계값(세션 확인 제외)",
                                      "session": "세션 임계값(로그인 0.97)"}.get)
        s = (sw[sw.sweep == which].groupby("threshold")[["caught", "ato_caught", "normal_step_up"]]
             .agg(["mean", "min", "max"]))
        s.columns = [f"{a}_{b}" for a, b in s.columns]
        s = s.reset_index()
        long = pd.concat([s.assign(지표=name, 평균=s[f"{k}_mean"], 최소=s[f"{k}_min"], 최대=s[f"{k}_max"])
                          for k, name in (("caught", "공격 탐지율"), ("ato_caught", "표적 탈취 탐지율"),
                                          ("normal_step_up", "정상 추가 인증"))])
        current = step_up if which == "login" else session_step_up
        rule = alt.Chart(pd.DataFrame({"t": [current]})).mark_rule(strokeDash=[4, 4]).encode(x="t:Q")
        for metric, domain in (("공격 탐지율|표적 탈취 탐지율", [0.6, 1.0]), ("정상 추가 인증", [0, 0.1])):
            part = long[long.지표.str.fullmatch(metric)]
            base_chart = alt.Chart(part).encode(
                x=alt.X("threshold:Q", title="임계값", scale=alt.Scale(zero=False)),
                color=alt.Color("지표:N", legend=alt.Legend(orient="right", title=None),
                                scale=alt.Scale(domain=["공격 탐지율", "표적 탈취 탐지율", "정상 추가 인증"],
                                                range=["#2b6cb0", "#2f855a", "#d1453b"])))
            band = base_chart.mark_area(opacity=0.15).encode(
                y=alt.Y("최소:Q", scale=alt.Scale(domain=domain), axis=alt.Axis(format="%"), title=None),
                y2="최대:Q")
            line = base_chart.mark_line().encode(y="평균:Q", tooltip=["threshold", "지표", alt.Tooltip("평균:Q", format=".1%")])
            layers = band + line + rule
            if metric == "정상 추가 인증":
                budget = alt.Chart(pd.DataFrame({"y": [0.03]})).mark_rule(color="#d1453b", strokeDash=[2, 2]).encode(y="y:Q")
                layers += budget
            st.altair_chart(layers.properties(height=300), width="stretch")
        st.caption("선 = 시드 평균, 띠 = 최소~최대, 점선 = 사이드바의 현재 임계값. "
                   "빨간 점선은 운영 기준(정상 추가 인증 합계 3% 이내)입니다.")

with tab_live:
    st.subheader("실시간 API 체험")
    st.caption("`atoguard.service.Scorer`(FastAPI와 같은 채점기)를 직접 부릅니다. 임계값은 운영값으로 고정입니다. "
               "판정할 때마다 준비된 채점기의 사본을 쓰므로, 앞서 누른 예시가 다음 결과에 영향을 주지 않습니다.")
    presets = demo_presets(raw(seed))
    usual_pages, usual_secs = usual_session(raw(seed))
    hints = {
        "평소 로그인": "이 사용자가 앞 30일 동안 가장 자주 쓴 도시·IP·기기입니다.",
        "해외 데이터센터": "처음 보는 국가·기기의 데이터센터 IP입니다.",
        "같은 도시 + 위조 기기": "공격자가 피해자의 기기 ID를 베끼고 같은 도시·평소 시각에 들어온 경우입니다. "
                              "도시·시각·기기 ID만 보면 평소와 구분되지 않지만, 기기 키가 없어 기기 증명을 붙일 수 "
                              "없으므로 추가 인증에 걸립니다. '진짜 기기의 증명 포함'을 켜면 진짜 사용자처럼 통과합니다.",
    }

    def _reset_demo():
        for k in ("verdict", "session_verdict", "demo"):
            st.session_state.pop(k, None)

    name = st.radio("예시", list(presets), horizontal=True, on_change=_reset_demo)
    st.caption(hints[name])
    p = presets[name]
    with st.form("login"):
        a, b, c3 = st.columns(3)
        k = f"demo_{seed}_{name}_"  # 예시·시드가 바뀌면 입력칸도 그 예시 값으로 새로 채운다
        ip_types, uas = ["mobile", "residential", "datacenter"], ["mobile", "pc"]
        ev = dict(user_id=a.text_input("계정", p["user_id"], key=k + "user"),
                  ip=b.text_input("IP", p["ip"], key=k + "ip"),
                  ip_type=c3.selectbox("IP 종류", ip_types, ip_types.index(p["ip_type"]), key=k + "ipt"),
                  country=a.text_input("국가", p["country"], key=k + "country"),
                  city=b.text_input("도시", p["city"], key=k + "city"),
                  device_id=c3.text_input("기기 ID", p["device_id"], key=k + "dev"),
                  ua=a.selectbox("기기 종류", uas, uas.index(p["ua"]), key=k + "ua"),
                  lat=b.number_input("위도", -90.0, 90.0, p["lat"], key=k + "lat"),
                  lon=c3.number_input("경도", -180.0, 180.0, p["lon"], key=k + "lon"),
                  success=True, ts=p["ts"])
        st.caption(f"로그인 시각: {p['ts']:%Y-%m-%d %H:%M} UTC (이 사용자의 마지막 기록 하루 뒤, 같은 시각)")
        signed = st.checkbox("진짜 기기의 기기 증명 포함", name != "같은 도시 + 위조 기기", key=k + "proof",
                             help="진짜 기기는 등록 때 받은 기기 키로 로그인마다 증명을 만듭니다. "
                                  "기기 ID를 베낀 공격자는 키가 없어 증명을 못 붙입니다.")
        if st.form_submit_button("로그인 판정"):
            if signed:
                sec = device_secret(DEMO_DEVICE_KEY, ev["user_id"], ev["device_id"])
                ev["device_proof"] = device_proof(sec, ev["user_id"], ev["device_id"], ev["ts"])
            demo = scorer(seed).clone()
            st.session_state.update(demo=demo, verdict=demo.login(ev))
            st.session_state.pop("session_verdict", None)

    def _show(v: dict, title: str) -> None:
        st.markdown(f"**{title}: {DECISION_KO[v['decision']]}** · 로그인 위험도 {v['risk']:.4f}"
                    + f" · 기기: {DEVICE_CHECK_KO[v['device_check']]}"
                    + (f" · 걸린 규칙: {', '.join(v['rule_hits'])}" if v["rule_hits"] else ""))
        st.info(v["summary"])

    v = st.session_state.get("verdict")
    if v:
        _show(v, "로그인 시점")
        if v["decision"] == "allow":
            st.write(f"통과했으니, 계정·결제 페이지에 들어가는 순간 한 번 더 봅니다. "
                     f"이 사용자는 평소 {usual_pages}페이지·{usual_secs:.0f}초쯤 뒤에 들어갑니다(기본값).")
            x, y = st.columns(2)
            pages = x.number_input("계정 페이지 전까지 본 페이지 수", 0, 30, usual_pages)
            secs = y.number_input("로그인부터 걸린 초", 0.0, 3600.0, usual_secs)
            if st.button("계정 페이지 진입 판정"):
                # 같은 로그인으로 조건을 바꿔 여러 번 눌러도 결과가 섞이지 않게 사본에서 판정
                st.session_state.session_verdict = (
                    st.session_state.demo.clone().account_page(v["login_id"], int(pages), float(secs)))
            sv = st.session_state.get("session_verdict")
            if sv:
                caught = sv["decision"] == "step_up_session"
                st.markdown(f"**계정 페이지 진입: {DECISION_KO[sv['decision']]}** · 세션 점수 "
                            f"{sv['session_score']:.3f} {'≥' if caught else '<'} 기준 {R.SESSION_STEP_UP:.2f}")
                st.caption("세션 점수는 이 사용자의 평소 탐색 습관(계정 페이지까지 본 페이지 수·걸린 시간)과 "
                           "얼마나 다른지입니다. 기준 이상이면 세션 2차 인증을 요구합니다.")

with tab_signup:
    st.subheader("회원가입 봇·어뷰징")
    st.caption("합성 가입 로그(60일) 중 뒤 30일. 시드는 사이드바 값을 쓰고, 임계값은 운영값으로 고정입니다 "
               f"(추가 인증 {SD.VERIFY}, 차단 {SD.BLOCK}, 포인트 보류: 위험도 {SD.HOLD_RISK} 이상이면서 "
               f"가입 {SD.HOLD_HOURS:.0f}시간 안에 사용).")
    sdf = signups_scored(seed)
    sres = SD.evaluate(sdf)
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("공격 막은 비율", f"{sres['attack_stopped']:.1%}", help="가입 시점 추가 인증·차단 또는 포인트 지급 보류")
    m2.metric("정상 가입 추가 인증", f"{sres['normal_verify']:.1%}")
    m3.metric("정상 가입 차단", f"{sres['normal_block']:.2%}")
    m4.metric("정상 포인트 보류", f"{sres['normal_hold']:.1%}", help="포인트를 쓴 정상 가입 중")
    st.caption(f"공격 가입 {sres['attack']:,}건 · 정상 가입 {sres['normal']:,}건 · "
               f"정상 추가 인증 중 가입 급증 때문 {sres['normal_surge_verify']:.1%}")
    st.dataframe(signup_breakdown(sdf), width="stretch",
                 column_config={"가입 시점에 막음": st.column_config.ProgressColumn(format="percent", min_value=0, max_value=1),
                                "포인트 보류 포함": st.column_config.ProgressColumn(format="percent", min_value=0, max_value=1)})
    st.caption("작업장은 사람이 사람 속도로 가입해 가입 시점 신호가 약합니다. 가입 직후 포인트를 쓰는 경향이 강해 "
               "포인트 지급 시점의 2차 확인이 효과가 큽니다.")

    with st.expander(f"검토 목록 ({len(signup_review(sdf)):,}건, 위험도 높은 순)"):
        st.dataframe(signup_review(sdf), width="stretch", hide_index=True, height=360,
                     column_config={"시각": st.column_config.DatetimeColumn(format="MM/DD HH:mm"),
                                    "위험도": st.column_config.NumberColumn(format="%.4f"),
                                    "근거": st.column_config.TextColumn(width="large")})

    st.markdown("#### 실시간 가입 체험")
    st.caption("`atoguard.signup.service.SignupScorer`(API `/v1/signups`와 같은 채점기)를 부릅니다. "
               "판정마다 준비된 채점기의 사본을 쓰므로 앞선 클릭이 결과를 바꾸지 않습니다.")
    spresets = signup_presets(signups_raw(seed))

    def _reset_signup():
        for k in ("s_verdict", "s_reward", "s_demo"):
            st.session_state.pop(k, None)

    sname = st.radio("가입 예시", list(spresets), horizontal=True, on_change=_reset_signup)
    sp = spresets[sname]
    with st.form("signup"):
        a, b, c3 = st.columns(3)
        k = f"su_{seed}_{sname}_"
        ip_types = ["mobile", "residential", "datacenter"]
        sev = dict(email=a.text_input("메일", sp["email"], key=k + "email"),
                   ip=b.text_input("IP", sp["ip"], key=k + "ip"),
                   ip_type=c3.selectbox("IP 종류", ip_types, ip_types.index(sp["ip_type"]), key=k + "ipt"),
                   device_id=a.text_input("기기 ID", sp["device_id"], key=k + "dev"),
                   form_secs=b.number_input("양식 작성 초", 0.0, 3600.0, sp["form_secs"], key=k + "secs"),
                   input_events=c3.number_input("입력 이벤트 수", 0, 1000, sp["input_events"], key=k + "inp"),
                   referral_code=a.text_input("추천 코드", sp["referral_code"], key=k + "ref"),
                   country="KR", ts=sp["ts"])
        st.caption(f"가입 시각: {sp['ts']:%Y-%m-%d %H:%M} (앞 30일 마지막 가입 1시간 뒤)")
        if st.form_submit_button("가입 판정"):
            try:
                demo = signup_scorer(seed).clone()
                st.session_state.update(s_demo=demo, s_verdict=demo.signup(sev))
                st.session_state.pop("s_reward", None)
            except (ValueError, KeyError) as e:
                st.error(f"입력을 확인해 주세요: {e}")
    sv = st.session_state.get("s_verdict")
    if sv:
        st.markdown(f"**가입 시점: {SIGNUP_KO[sv['decision']]}** · 위험도 {sv['risk']:.4f}")
        st.info(sv["summary"])
        if sv["decision"] != "block":
            h1, h2, h3 = st.columns([1, 1, 1])
            hours = h1.number_input("가입 몇 시간 뒤 웰컴 포인트를 쓰나요?", 0.0, 720.0, 0.5, step=0.5)
            demo_phone = {"쉬운 봇": "070-4821-1234"}.get(sname, "010-2468-1357")
            phone = h2.text_input("문자 인증한 휴대폰 번호", demo_phone, key=f"su_{seed}_{sname}_phone",
                                  help="웰컴 포인트는 휴대폰 번호 하나당 한 번. 비우면 인증 없음")
            reused = h3.checkbox("이 번호로 다른 계정이 이미 포인트를 받음", False, key=f"su_{seed}_{sname}_reused")
            if st.button("포인트 사용 판정"):
                demo = st.session_state.s_demo.clone()
                when = sp["ts"] + pd.Timedelta(hours=hours)
                if reused:  # 어제 다른 계정이 같은 번호로 받은 기록(가입 직후 사용 아님)
                    demo.record_redemption(when - pd.Timedelta(days=1), 72.0, phone)
                st.session_state.s_reward = demo.reward(sv["signup_id"], when, phone or None)
            rv = st.session_state.get("s_reward")
            if rv:
                st.markdown(f"**포인트 사용: {'지급 보류·검토' if rv['reward_hold'] else '지급'}** · "
                            f"가입 위험도 {rv['risk']:.3f} (보류 기준 {SD.HOLD_RISK}), "
                            f"가입 {rv['redeem_hours']:.1f}시간 뒤 (기준 {SD.HOLD_HOURS:.0f}시간 안)")
                st.info(rv["summary"])
            wave = signup_scorer(seed).quick_redeems_before(sp["ts"] + pd.Timedelta(hours=hours))
            st.caption(f"그 시각 직전 24시간 사이트 전체의 가입 직후 포인트 사용: **{wave}건** "
                       f"(기준 {SD.QUICK_REDEEM_PER_DAY}건). 기준 이상이면 느린 가입 봇이 도는 중으로 보고, "
                       f"가입 {SD.HOLD_HOURS:.0f}시간 안의 사용은 위험도와 상관없이 모두 보류합니다.")

    st.markdown("#### 어려운 봇 몰아치기")
    st.caption("주거용 IP·매번 다른 기기·사람 속도·흔한 이름 메일로 가입하는 봇 40건을 1시간 동안 넣습니다. "
               f"한 건씩은 사람과 구분되지 않지만, 사이트 전체 가입이 시간당 {SD.SURGE_PER_HOUR}건을 넘으면 "
               "그때부터 모두 추가 인증을 받습니다. 며칠에 걸쳐 조금씩 들어오는 봇은 가입 시점에는 못 잡고, "
               "포인트를 가입 직후에 쓰면 포인트 지급 시점(24시간 단위 모아 보기)에서 잡습니다.")
    if st.button("40건 재생"):
        st.session_state[f"campaign_{seed}"] = hard_bot_campaign(signup_scorer(seed).clone(),
                                                      spresets["정상 가입"]["ts"])
    camp = st.session_state.get(f"campaign_{seed}")
    if camp is not None:
        passed = (camp["판정"] == "통과").sum()
        first = camp.loc[camp["판정"] != "통과", "순서"].min()
        st.markdown(f"**40건 중 통과 {passed}건** · 추가 인증·차단 {40 - passed}건(처음 걸린 건 {first}번째)"
                    if pd.notna(first) else "**40건 모두 통과**")
        chart = alt.Chart(camp).mark_bar().encode(
            x=alt.X("순서:O", title="가입 순서"), y=alt.Y("위험도:Q", scale=alt.Scale(domain=[0, 1])),
            color=alt.Color("판정:N", scale=alt.Scale(domain=list(SIGNUP_KO.values()),
                                                     range=["#9aa0a6", "#e8890c", "#d1453b"]),
                            legend=alt.Legend(orient="bottom")),
            tooltip=["순서", "판정", "위험도", "걸린 규칙"])
        st.altair_chart(chart.properties(height=220), width="stretch")
