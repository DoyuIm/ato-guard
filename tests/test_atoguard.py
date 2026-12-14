import pandas as pd

from atoguard.features import build_features, build_session_features
from atoguard.generate import generate
from atoguard.pipeline import evaluate, run
from atoguard.risk import decide
from atoguard.rules import apply_rules
from atoguard.summarize import template_summary

T0 = pd.Timestamp("2026-08-01 09:00")


def ev(minutes, user="u1", ip="1.1.1.1", city="Seoul", latlon=(37.57, 126.98),
       country="KR", device="d1", ok=True, ip_type="mobile", action="none"):
    return dict(ts=T0 + pd.Timedelta(minutes=minutes), user_id=user, ip=ip,
                ip_type=ip_type, country=country, city=city, lat=latlon[0],
                lon=latlon[1], device_id=device, ua="mobile", success=ok,
                action=action, label=0, attack_type="normal")


def test_impossible_travel_and_new_country():
    df = pd.DataFrame([ev(0), ev(10, country="US", city="Los Angeles",
                                 latlon=(34.05, -118.24), device="x")])
    f = build_features(df)
    assert f.speed_kmh.iloc[1] > 900
    assert f.new_country.iloc[1] == 1 and f.new_device.iloc[1] == 1
    assert f.new_country.iloc[0] == 0  # 기록이 없으면 '새 국가'로 치지 않는다


def test_failed_attempts_do_not_become_history():
    df = pd.DataFrame([ev(0, device="atk", ok=False), ev(1, device="atk")])
    f = build_features(df)
    assert f.new_device.iloc[1] == 1
    assert f.acct_fails_1h.iloc[1] == 1


def test_ip_burst_rule_uses_only_past_events():
    rows = [ev(i * 0.1, user=f"u{i}", ip="9.9.9.9", ok=False) for i in range(12)]
    r = apply_rules(pd.DataFrame(rows), bad_ips=set())
    assert r.rule_score.iloc[0] == 0
    assert "ip_many_accounts" in r.rule_hits.iloc[5]
    assert "ip_fail_burst" in r.rule_hits.iloc[10]


def test_model_alone_never_blocks():
    df = pd.DataFrame(dict(rule_score=[0.0, 1.0], model_score=[1.0, 0.0],
                           speed_kmh=[0.0, 0.0], action=["none", "none"]))
    assert list(decide(df).decision) == ["step_up", "block"]


def test_sensitive_action_escalates():
    df = pd.DataFrame(dict(rule_score=[0.0], model_score=[0.9], speed_kmh=[0.0],
                           action=["password_change"]))
    assert decide(df).decision.iloc[0] == "step_up_action"


def test_end_to_end_small():
    df = run(n_users=120, seed=3)
    res = evaluate(df)
    assert res["attack_caught_rate"] > 0.7
    assert res["normal_step_up_rate"] < 0.06
    row = df[df.decision != "allow"].iloc[0]
    assert row.user_id in template_summary(row)


def test_session_features_compare_with_users_own_past():
    df = pd.DataFrame(dict(user_id=["u1"] * 3, visited_account=[True, False, True],
                           pages_before_account=[5, float("nan"), 0],
                           secs_to_account=[200.0, float("nan"), 5.0]))
    f = build_session_features(df)
    assert f.s_secs_vs_usual.iloc[0] == 0  # 과거 기록이 없으면 평소 대비 0
    assert pd.isna(f.s_pages_before.iloc[1])  # 계정 페이지에 안 갔으면 NaN
    assert f.s_secs_vs_usual.iloc[2] < 0 and f.s_before_vs_usual.iloc[2] == -5


def test_session_step_up_only_after_login_allowed():
    df = pd.DataFrame(dict(rule_score=[0.0, 0.0, 0.0], model_score=[0.5, 0.5, 0.99],
                           speed_kmh=[0.0] * 3, action=["none"] * 3,
                           session_score=[0.99, float("nan"), 0.99]))
    out = decide(df)
    assert list(out.decision) == ["step_up_session", "allow", "step_up"]
    assert list(out.login_decision) == ["allow", "allow", "step_up"]


def test_session_generation_keeps_login_data_identical():
    a, _ = generate(n_users=60, seed=5, nav_habit=True)
    b, _ = generate(n_users=60, seed=5, nav_habit=False)
    login_cols = ["ts", "user_id", "ip", "device_id", "success", "action", "label"]
    pd.testing.assert_frame_equal(a[login_cols], b[login_cols])


def test_higher_threshold_never_adds_step_ups():
    df = run(n_users=80, seed=3)
    low = decide(df, step_up=0.95, session_step_up=0.90)
    high = decide(df, step_up=0.99, session_step_up=0.99)
    assert ((high.decision != "allow") <= (low.decision != "allow")).all()
    pd.testing.assert_frame_equal(decide(df), decide(df, step_up=0.97, session_step_up=0.96))


def test_sweep_summary_has_mean_and_range():
    from atoguard.sweep import summarize
    res = pd.DataFrame(dict(sweep=["login"] * 2, seed=[1, 2], threshold=[0.97] * 2,
                            caught=[0.9, 1.0], ato_caught=[0.8, 1.0], normal_step_up=[0.02, 0.04]))
    s = summarize(res).iloc[0]
    assert s.caught_mean == 0.95 and s.normal_step_up_min == 0.02 and s.normal_step_up_max == 0.04


def _event(r):
    return dict(user_id=r.user_id, ip=r.ip, ip_type=r.ip_type, country=r.country, city=r.city,
                lat=float(r.lat), lon=float(r.lon), device_id=r.device_id, ua=r.ua,
                success=bool(r.success), ts=r.ts)


def test_realtime_scorer_matches_batch_pipeline():
    from atoguard.pipeline import SPLIT
    from atoguard.service import Scorer
    batch = run(n_users=40, seed=3)
    scorer = Scorer.bootstrap(40, 3, shadow=True)  # 배치(섀도 모드)와 같은 학습 방식
    live, _ = generate(40, 3)
    window = (live.ts >= SPLIT) & (live.ts < SPLIT + pd.Timedelta(days=5))
    got = []
    for r in live[window].itertuples(index=False):
        v = scorer.login(_event(r))
        # 계정 페이지를 민감 행동보다 먼저 불러도 최종 판정은 같아야 한다
        if r.visited_account:
            v = scorer.account_page(v["login_id"], r.pages_before_account, r.secs_to_account)
        if r.action != "none":
            v = scorer.sensitive_action(v["login_id"], r.action)
        got.append(v)
    want = batch[window.values]
    assert [g["decision"] for g in got] == list(want.decision)
    assert [g["model_score"] for g in got] == list(want.model_score)


def test_api_endpoints():
    from fastapi.testclient import TestClient
    from atoguard.api import create_app
    from atoguard.pipeline import SPLIT
    from atoguard.service import Scorer
    df, bad_ips = generate(40, 3)
    with TestClient(create_app(Scorer.bootstrap(40, 3))) as client:
        assert client.get("/health").json() == {"status": "ok"}
        last = df[(df.ts < SPLIT) & df.success & (df.label == 0)].iloc[-1]
        normal = _event(last) | dict(ts=str(last.ts + pd.Timedelta(days=1)))
        r = client.post("/v1/logins", json=normal).json()
        assert r["decision"] == "allow"
        page = client.post(f"/v1/logins/{r['login_id']}/account-page",
                           json=dict(pages_before=3, secs=120)).json()
        assert page["session_score"] is not None
        attack = normal | dict(ip=sorted(bad_ips)[0], ip_type="datacenter", country="RU",
                               city="Moscow", lat=55.75, lon=37.62, device_id="atk", ua="pc")
        r = client.post("/v1/logins", json=attack).json()
        assert r["decision"] == "block" and "known_bad_ip" in r["rule_hits"]
        failed = client.post("/v1/logins", json=normal | dict(success=False)).json()
        assert client.post(f"/v1/logins/{failed['login_id']}/account-page",
                           json=dict(pages_before=0, secs=3)).status_code == 409
        assert client.post("/v1/logins/nope/action", json=dict(action="points_redeem")).status_code == 404
        assert client.post("/v1/logins", json=normal | dict(ip_type="vpn")).status_code == 422


def _known_login(n_users=40, seed=3):
    """앞 30일 중 마지막 정상 성공 로그인 하나를 하루 뒤 시각으로 옮긴 이벤트."""
    from atoguard.pipeline import SPLIT
    df, bad_ips = generate(n_users, seed)
    last = df[(df.ts < SPLIT) & df.success & (df.label == 0)].iloc[-1]
    return _event(last) | dict(ts=last.ts + pd.Timedelta(days=1)), bad_ips


def test_blocked_or_stepped_up_logins_do_not_become_habits():
    """운영 모드: 막힌 공격자의 기기·국가가 평소 패턴이 되어 재시도가 통과하면 안 된다."""
    from atoguard.service import Scorer
    scorer = Scorer.bootstrap(40, 3)
    normal, _ = _known_login()
    attack = normal | dict(ip="91.2.3.4", ip_type="residential", country="RU", city="Moscow",
                           lat=55.75, lon=37.62, device_id="atk", ua="pc")
    for i in range(5):
        v = scorer.login(attack | dict(ts=attack["ts"] + pd.Timedelta(minutes=i)))
        assert v["decision"] != "allow"
    # 섀도 모드(배치와 같음)는 판정과 상관없이 배워서 두 번째부터 통과한다: 차이를 고정해 둔다
    shadow = Scorer.bootstrap(40, 3, shadow=True)
    shadow.login(attack)
    assert shadow.login(attack | dict(ts=attack["ts"] + pd.Timedelta(minutes=1)))["decision"] == "allow"


def test_verified_step_up_is_learned_once():
    from atoguard.service import Scorer
    scorer = Scorer.bootstrap(40, 3)
    normal, _ = _known_login()
    trip = normal | dict(ip="223.1.2.3", country="JP", city="Tokyo", lat=35.68, lon=139.69,
                         device_id="new_phone", ts=normal["ts"] + pd.Timedelta(days=1))
    v = scorer.login(trip)
    assert v["decision"] != "allow"
    scorer.verified(v["login_id"])  # 사용자가 OTP를 통과함
    again = scorer.login(trip | dict(ts=trip["ts"] + pd.Timedelta(hours=2)))
    assert again["risk"] < v["risk"]


def test_datacenter_ip_always_needs_step_up():
    from atoguard.service import Scorer
    scorer = Scorer.bootstrap(40, 3)
    normal, _ = _known_login()
    v = scorer.login(normal | dict(ip="45.9.9.9", ip_type="datacenter"))
    assert v["decision"] in {"step_up", "block"} and "datacenter_ip" in v["rule_hits"]


def test_api_rejects_bad_input_and_sessionless_calls():
    from fastapi.testclient import TestClient
    from atoguard.api import create_app
    from atoguard.service import Scorer
    normal, bad_ips = _known_login()
    normal = normal | dict(ts=str(normal["ts"]))
    with TestClient(create_app(Scorer.bootstrap(40, 3))) as client:
        post = lambda body: client.post("/v1/logins", json=body)
        for bad in (dict(lat=999), dict(lon=-200), dict(user_id=""), dict(ip="not-an-ip"),
                    dict(country="Korea"), dict(device_id=""), dict(ts="2999-01-01T00:00:00")):
            assert post(normal | bad).status_code == 422, bad
        assert post(normal).status_code == 200
        # 같은 계정의 마지막 시도보다 과거 시각
        assert post(normal | dict(ts="2001-01-01T00:00:00")).status_code == 409
        later = str(pd.Timestamp(normal["ts"]) + pd.Timedelta(minutes=5))
        failed = post(normal | dict(ts=later, success=False)).json()
        for path, body in (("action", dict(action="points_redeem")), ("verified", None)):
            assert client.post(f"/v1/logins/{failed['login_id']}/{path}", json=body).status_code == 409
        blocked = post(normal | dict(ts=later, ip=sorted(bad_ips)[0], ip_type="datacenter",
                                     country="RU", city="Moscow", lat=55.75, lon=37.62,
                                     device_id="atk", ua="pc")).json()
        assert blocked["decision"] == "block"
        assert client.post(f"/v1/logins/{blocked['login_id']}/action",
                           json=dict(action="password_change")).status_code == 409
        # 시간대가 붙은 시각도 받는다
        assert post(normal | dict(ts="2026-09-01T00:00:00+09:00", user_id="u_new")).status_code == 200


def test_dashboard_tables_follow_decisions():
    from atoguard.dashboard_data import attack_breakdown, missed_attacks, review_queue
    df = run(n_users=60, seed=3)
    q = review_queue(df)
    assert len(q) and (q["판정"] != "통과").all() and q["위험도"].is_monotonic_decreasing
    m = missed_attacks(df)
    from atoguard.pipeline import SPLIT
    shadow_attacks = df[(df.ts >= SPLIT) & df.success & (df.label == 1)]
    assert attack_breakdown(df)["합계"].sum() >= len(m)
    loose = missed_attacks(decide(df, step_up=0.90, session_step_up=0.80))
    assert len(loose) <= len(m) <= len(shadow_attacks)


def test_dashboard_page_runs_and_slider_changes_metrics():
    from pathlib import Path
    from streamlit.testing.v1 import AppTest
    at = AppTest.from_file(str(Path(__file__).parents[1] / "dashboard.py"), default_timeout=180).run()
    assert not at.exception
    before = at.metric[2].value  # 정상 로그인 추가 인증
    at.slider(key="t_login").set_value(0.90).run()
    assert not at.exception and at.metric[2].value != before


def test_demo_presets_use_users_own_habits():
    from atoguard.dashboard_data import demo_presets, usual_session
    from atoguard.pipeline import SPLIT
    df, _ = generate(40, 3)
    p = demo_presets(df, "u0001")["평소 로그인"]
    past = df[(df.ts < SPLIT) & (df.user_id == "u0001") & df.success & (df.label == 0)]
    assert p["city"] == past.city.mode()[0] and p["device_id"] in set(past.device_id)
    pages, secs = usual_session(df, "u0001")
    assert pages >= 0 and secs > 0


def test_dashboard_live_demo_is_repeatable_and_resets_on_preset_change():
    from pathlib import Path
    from streamlit.testing.v1 import AppTest
    at = AppTest.from_file(str(Path(__file__).parents[1] / "dashboard.py"), default_timeout=180).run()
    submit = lambda: next(b for b in at.button if b.label == "로그인 판정").click().run()
    preset = lambda: next(r for r in at.radio if r.label == "예시")
    preset().set_value("해외 데이터센터").run()
    submit()
    first = at.info[0].value
    preset().set_value("평소 로그인").run()
    assert not at.info  # 예시를 바꾸면 이전 결과가 지워진다
    preset().set_value("해외 데이터센터").run()
    submit()
    assert not at.exception and at.info[0].value == first  # 앞선 클릭이 결과를 바꾸지 않는다


def test_llm_summary_falls_back_claude_then_gemini_then_template(monkeypatch):
    from atoguard import summarize as S
    row = run(n_users=40, seed=3).query("decision != 'allow'").iloc[0]
    monkeypatch.setattr(S, "_disabled", set())
    for k in ("ANTHROPIC_API_KEY", "GEMINI_API_KEY", "LLM_PROVIDER"):
        monkeypatch.delenv(k, raising=False)
    assert S.providers() == [] and S.llm_summary(row) == S.template_summary(row)

    monkeypatch.setenv("ANTHROPIC_API_KEY", "test")
    monkeypatch.setenv("GEMINI_API_KEY", "test")
    calls = []
    monkeypatch.setattr(S, "_claude", lambda base: calls.append("claude") or None)  # 키 만료 등으로 실패
    monkeypatch.setattr(S, "_gemini", lambda base: calls.append("gemini") or "gemini 요약")
    assert S.providers() == ["claude", "gemini"]
    assert S.llm_summary(row) == "gemini 요약" and calls == ["claude", "gemini"]

    monkeypatch.setenv("LLM_PROVIDER", "template")
    assert S.llm_summary(row) == S.template_summary(row)
    monkeypatch.setenv("LLM_PROVIDER", "auto")
    S._disabled.add("claude")  # 키가 거부되면 같은 실행에서 다시 시도하지 않는다
    assert S.providers() == ["gemini"]


def test_model_comparison_matches_false_positives():
    from atoguard.compare import VARIANTS, compare_seed
    rows = {r["variant"]: r for r in compare_seed(run(n_users=80, seed=3), 3)}
    assert set(rows) == set(VARIANTS)
    target = rows["if"]["normal_step_up"]
    for r in rows.values():
        assert 0 <= r["roc_auc"] <= 1 and r["hard_ato_caught"] <= r["hard_ato"]
        assert r["normal_step_up"] <= target + 1e-9  # 같은 오탐(또는 그 이하)에서 비교한다


def test_summary_checker_catches_invented_and_missing_evidence():
    from atoguard.summary_check import check, sample
    from atoguard import summarize as S
    rows = sample(run(n_users=80, seed=3), 10)
    for r in rows.itertuples():  # 템플릿 요약 자체는 항상 통과해야 한다
        c = check(r, S.template_summary(r))
        assert c["invented_numbers"] == "" and c["coverage"] == 1 and c["keeps_ids"] and not c["markdown"]
    r = rows.iloc[0]
    bad = check(r, f"계정 {r.user_id}이 **{r.decision}** 판정, 위험도 0.123.")
    assert "0.123" in bad["invented_numbers"] and bad["markdown"]
    assert bad["coverage"] < 1 or not S.evidence(r)


def _signup(minutes, ip="223.1.1.1", device="d1", email="kimminsu95@gmail.com", ref="", secs=40.0,
            ip_type="mobile", redeem=float("nan"), label=0):
    return dict(ts=T0 + pd.Timedelta(minutes=minutes), signup_id=f"s{minutes}", ip=ip, ip_type=ip_type,
                country="KR", device_id=device, email=email, form_secs=secs, input_events=30,
                referral_code=ref, redeem_hours=redeem, label=label, attack_type="normal", hard=False)


def test_signup_features_and_rules_use_only_past_signups():
    from atoguard.signup.detect import apply_signup_rules, build_signup_features
    rows = [_signup(i, device="shared", email=f"kimminsu{1000 + i}@gmail.com") for i in range(5)]
    f = apply_signup_rules(build_signup_features(pd.DataFrame(rows)))
    assert list(f.device_accounts) == [0, 1, 2, 3, 4] and list(f.stem_recent_1h) == [0, 1, 2, 3, 4]
    assert f.rule_score.iloc[0] == 0 and "device_reuse" in f.rule_hits.iloc[3]
    assert "email_pattern" in f.rule_hits.iloc[3] and f.strong_rule.iloc[3]
    one = apply_signup_rules(build_signup_features(pd.DataFrame([_signup(0, email="a@mailinator.com")])))
    assert "disposable_email" in one.rule_hits.iloc[0]


def test_signup_reward_hold_needs_risk_and_quick_redeem():
    from atoguard.signup.detect import decide_signup
    df = pd.DataFrame(dict(rule_score=[0.7, 0.7, 0.0, 1.0], strong_rule=[False, False, False, True],
                           model_score=[0.5, 0.5, 0.5, 0.999], redeem_hours=[0.5, 30.0, 0.5, 0.5]))
    out = decide_signup(df)
    assert list(out.reward_hold) == [True, False, False, False]  # 차단된 가입은 보류 대상이 아님
    assert list(out.decision) == ["allow", "allow", "allow", "block"]


def test_signup_end_to_end():
    from atoguard.signup.detect import evaluate, run
    res = evaluate(run(seed=7))
    assert res["attack_stopped"] > 0.9 and res["normal_verify"] < 0.06 and res["normal_block"] < 0.01


def _signup_event(r):
    return dict(email=r.email, ip=r.ip, ip_type=r.ip_type, country=r.country, device_id=r.device_id,
                form_secs=float(r.form_secs), input_events=int(r.input_events),
                referral_code=r.referral_code, ts=r.ts)


def test_realtime_signup_scorer_matches_batch():
    """가입과 포인트 사용을 실제 시간순으로 섞어 넣으면 실시간 판정·지급 보류가 배치와 같다."""
    import numpy as np
    from atoguard.pipeline import SPLIT
    from atoguard.signup.detect import run
    from atoguard.signup.generate import generate as gen_signups
    from atoguard.signup.service import SignupScorer
    batch, live = run(seed=11), gen_signups(11)
    scorer = SignupScorer.bootstrap(11)
    w_end = SPLIT + pd.Timedelta(days=7)
    window = (live.ts >= SPLIT) & (live.ts < w_end)
    used = live.redeem_hours.notna()
    when = live.ts + pd.to_timedelta(live.redeem_hours, unit="h")
    events = [(r.ts, 0, i) for i, r in live[window].iterrows()]
    events += [(when[i], 1, i) for i in live[window & used].index]
    # 준비 기간에 가입했지만 포인트는 섀도 기간에 쓴 사용자(실서비스에서는 재시작 전 가입자)
    alive_before = (batch.decision != "block") & (live.ts < SPLIT) & used & (when >= SPLIT) & (when < w_end)
    events += [(when[i], 2, i) for i in live[alive_before].index]
    ids, got = {}, {}
    for t, kind, i in sorted(events, key=lambda e: (e[0], e[1])):
        r = live.loc[i]
        if kind == 0:
            v = scorer.signup(_signup_event(r))
            ids[i], got[i] = v["signup_id"], v
        elif kind == 1 and got[i]["decision"] != "block":
            got[i] = scorer.reward(ids[i], t, r.phone)
        elif kind == 2:
            scorer.record_redemption(t, r.redeem_hours, r.phone)
    idx = live[window].index
    assert [got[i]["decision"] for i in idx] == list(batch.decision[idx])
    assert np.allclose([got[i]["model_score"] for i in idx], batch.model_score[idx])
    # 창 끝 뒤에 가입한 사람의 포인트 사용은 재생하지 않았으므로, 창 안에서 쓴 경우만 비교
    comp = [i for i in idx if not used[i] or when[i] < w_end]
    assert [bool(got[i]["reward_hold"]) for i in comp] == list(batch.reward_hold[comp])
    assert batch.reward_hold[comp].sum() > 0


def test_signup_api_endpoints():
    from fastapi.testclient import TestClient
    from atoguard.api import create_app
    from atoguard.dashboard_data import signup_presets
    from atoguard.service import Scorer
    from atoguard.signup.generate import generate as gen_signups
    from atoguard.signup.service import SignupScorer
    p = {k: v | dict(ts=str(v["ts"])) for k, v in signup_presets(gen_signups(7)).items()}
    with TestClient(create_app(Scorer.bootstrap(40, 3), SignupScorer.bootstrap(7))) as client:
        post = lambda body: client.post("/v1/signups", json=body)
        ok = post(p["정상 가입"]).json()
        assert ok["decision"] == "allow" and ok["reward_hold"] is None
        later = lambda h: str(pd.Timestamp(p["정상 가입"]["ts"]) + pd.Timedelta(hours=h))
        # 휴대폰 번호 하나당 웰컴 포인트 한 번. 몇십 시간 뒤(가입 직후가 아님)에 써도 적용된다
        claim = lambda sid, h, phone=None: client.post(f"/v1/signups/{sid}/reward",
                                                     json=dict(ts=later(h), phone=phone)).json()
        r = claim(ok["signup_id"], 30, "010-1234-5678")
        assert r["reward_hold"] is False and r["phone_check"] == "mobile" and r["phone_prior_claims"] == 0
        person = lambda k, h, email: p["정상 가입"] | dict(email=email, ts=later(h), device_id=f"phone_t{k}",
                                                         ip=f"223.41.8.{k}")  # 서로 다른 사람
        second = post(person(1, 0.05, "hanyerin3@daum.net")).json()
        again = claim(second["signup_id"], 31, "+82 10-1234-5678")  # 같은 번호, 다른 표기
        assert again["reward_hold"] is True and again["phone_prior_claims"] == 1
        assert "같은 휴대폰 번호로 이미 웰컴 포인트 신청 1회" in again["summary"]
        voip = post(person(2, 0.06, "ohjisoo7@naver.com")).json()
        assert claim(voip["signup_id"], 32, "070-1234-9999")["phone_check"] == "voip"
        nophone = post(person(3, 0.07, "kangyuna@gmail.com")).json()
        r = claim(nophone["signup_id"], 33)
        assert r["reward_hold"] is True and r["phone_check"] == "none" and "휴대폰 인증 없음" in r["summary"]
        bot = post(p["쉬운 봇"] | dict(ts=later(0.1))).json()
        assert bot["decision"] == "block" and "disposable_email" in bot["rule_hits"]
        assert client.post(f"/v1/signups/{bot['signup_id']}/reward", json=dict(ts=later(0.5))).status_code == 409
        # 데이터센터 IP(중간 규칙, 위험도 0.7 이상)로 가입하고 30분 만에 포인트 사용 → 보류
        mid = post(p["정상 가입"] | dict(email="choiyuna77@gmail.com", ip="45.77.1.2",
                                      ip_type="datacenter", device_id="pc_9", ts=later(0.2))).json()
        assert mid["decision"] != "block"
        held = claim(mid["signup_id"], 0.7, "010-5555-0101")  # 번호는 깨끗해도 위험도 + 가입 직후라 보류
        assert held["reward_hold"] is True and held["phone_prior_claims"] == 0
        assert client.post("/v1/signups/nope/reward", json={}).status_code == 404
        assert post(p["정상 가입"] | dict(ts="2001-01-01T00:00:00")).status_code == 409  # 시간 역순
        for bad in (dict(email="no-at-sign"), dict(ip="1.2.3"), dict(form_secs=-1), dict(device_id=""),
                    dict(ts="2999-01-01T00:00:00")):
            assert post(p["정상 가입"] | bad).status_code == 422, bad


def test_dashboard_signup_tab_demo_and_campaign():
    from pathlib import Path
    from streamlit.testing.v1 import AppTest
    at = AppTest.from_file(str(Path(__file__).parents[1] / "dashboard.py"), default_timeout=180).run()
    next(r for r in at.radio if r.label == "가입 예시").set_value("쉬운 봇").run()
    next(b for b in at.button if b.label == "가입 판정").click().run()
    assert not at.exception and any("[block]" in i.value for i in at.info)
    # 중간 위험 가입이 30분 만에 포인트를 쓰면 보류
    next(r for r in at.radio if r.label == "가입 예시").set_value("데이터센터 IP").run()
    next(b for b in at.button if b.label == "가입 판정").click().run()
    next(n for n in at.number_input if n.label.startswith("가입 몇 시간")).set_value(0.5).run()
    next(b for b in at.button if b.label == "포인트 사용 판정").click().run()
    assert any("지급 보류" in m.value for m in at.markdown)
    next(s for s in at.selectbox if s.label == "시드").set_value(11).run()
    assert not at.info  # 시드를 바꾸면 체험 결과가 지워진다
    next(b for b in at.button if b.label == "40건 재생").click().run()
    assert not at.exception and any("40건 중 통과" in m.value for m in at.markdown)


def test_api_key_required_when_configured():
    from fastapi.testclient import TestClient
    from atoguard.api import create_app
    from atoguard.service import Scorer
    from atoguard.signup.service import SignupScorer
    normal, _ = _known_login()
    normal = normal | dict(ts=str(normal["ts"]))
    app = create_app(Scorer.bootstrap(40, 3), SignupScorer.bootstrap(7), api_key="s3cret-test-key")
    with TestClient(app) as client:
        assert client.get("/health").status_code == 200  # 호스트 상태 확인은 키 없이
        assert client.post("/v1/logins", json=normal).status_code == 401
        assert client.post("/v1/logins", json=normal, headers={"X-API-Key": "wrong"}).status_code == 401
        assert client.post("/v1/signups/x/reward", json={}).status_code == 401  # 존재 여부도 안 알려 줌
        ok = client.post("/v1/logins", json=normal, headers={"X-API-Key": "s3cret-test-key"})
        assert ok.status_code == 200


def test_redteam_runs_against_app_and_reports_known_limits():
    """적대적 테스트를 앱 안에서 그대로 돌린다(기기 바인딩 켬). 쉬운 공격, 기기 위조(5·5b·5c), 느린 가입 봇(4·4c)은
    막고, 알려진 한계(계정마다 새 유심을 사는 봇, 4d)는 통과한다."""
    from fastapi.testclient import TestClient
    from atoguard import redteam as RT
    from atoguard.api import create_app
    from atoguard.service import Scorer
    from atoguard.signup.service import SignupScorer
    master = b"redteam-test-master"
    app = create_app(Scorer.bootstrap(500, 7, device_key=master), SignupScorer.bootstrap(7), api_key="k")
    with TestClient(app, headers={"X-API-Key": "k"}) as http:
        client = RT.Client("http://testserver", None)
        client.http = http
        logins, signups = RT.run(client, 500, 7, rng_seed=1, log=lambda *_: None, device_master=master)
    s = RT.summarize(logins, signups).set_index("시나리오")
    rate = lambda sc, kind: s[s.대상 == kind].loc[sc, "막은_비율"]
    assert rate("1 크리덴셜 스터핑", "스터핑") == 1 and rate("2 표적 탈취", "표적 탈취") == 1
    assert rate("3 봇 가입 몰아치기", "쉬운 봇") == 1
    # 정상 가입 오탐에는 봇 몰아치기와 같은 시간대의 급증 규칙, 느린 봇이 도는 동안 가입 직후 포인트를 쓴
    # 정상 사용자의 지급 보류가 섞여 있다. 보류만 따로도 상한을 둔다.
    assert rate("정상", "정상 로그인") < 0.05 and rate("정상", "정상 가입") < 0.25
    normal_signups = signups[signups.kind == "정상 가입"]
    assert ((normal_signups.decision == "allow") & (normal_signups.reward_hold == True)).mean() <= 0.1  # noqa: E712
    for sc, kind in (("5 같은 도시 위조 기기", "위조 기기 탈취"), ("5b 위조 기기 + 세션 흉내", "위조 기기 + 세션 흉내"),
                     ("5c 5b + 가짜 기기 증명", "위조 기기 + 가짜 증명")):
        assert rate(sc, kind) == 1, sc  # 기기 바인딩으로 막음
    assert rate("4 느린 공격", "느린 가입 봇") >= 0.9  # 포인트 지급 시점의 24시간 모아 보기로 막음
    assert rate("4c 느린 가입 봇 + 늦게 사용", "늦게 쓰는 가입 봇") >= 0.7  # 휴대폰 번호 묶기(유심 첫 사용만 통과)
    assert rate("4d 늦게 사용 + 계정마다 새 유심", "유심 사는 가입 봇") < 0.5  # 알려진 한계: 바뀌면 README도 고칠 것
    assert not normal_signups.summary.str.contains("휴대폰|070|같은 휴대폰").any()  # 정상은 번호 때문에 보류 안 됨


def test_api_times_are_utc_regardless_of_client_timezone():
    """한국(+09:00) 클라이언트가 보낸 '지금'은 받아들이고, 시간대 없는 한국 현지 시각(UTC보다 9시간 앞)은 미래로 거절."""
    from fastapi.testclient import TestClient
    from atoguard.api import create_app
    from atoguard.service import Scorer, utc_now
    normal, _ = _known_login()
    now = utc_now()
    with TestClient(create_app(Scorer.bootstrap(40, 3), api_key="")) as client:
        kst = (now + pd.Timedelta(hours=9)).tz_localize("Asia/Seoul").isoformat()
        assert client.post("/v1/logins", json=normal | dict(ts=kst)).status_code == 200
        naive_kst = str(now + pd.Timedelta(hours=9, minutes=1))
        assert client.post("/v1/logins", json=normal | dict(ts=naive_kst, user_id="u_x")).status_code == 422


def test_device_binding_blocks_spoofed_device_id():
    """5b: 피해자 기기 ID를 베껴도 기기 키가 없으면 증명을 못 만들어 추가 인증에 걸린다."""
    from atoguard.device import device_proof, device_secret
    from atoguard.service import Scorer
    master = b"test-master"
    normal, _ = _known_login()
    ts = pd.Timestamp(normal["ts"])
    plain = Scorer.bootstrap(40, 3)
    bound = Scorer.bootstrap(40, 3, device_key=master)
    base = plain.login(normal)
    secret = device_secret(master, normal["user_id"], normal["device_id"])
    ok = bound.clone().login(normal | dict(device_proof=device_proof(secret, normal["user_id"],
                                                                    normal["device_id"], ts)))
    assert ok["device_check"] == "verified" and ok["decision"] == base["decision"] == "allow"

    spoof = bound.clone().login(normal)  # 같은 도시·기기 ID·시각, 증명만 없음
    assert spoof["device_check"] == "missing" and spoof["decision"] == "step_up"
    assert "device_unverified" in spoof["rule_hits"] and "기기 증명 없음" in spoof["summary"]
    wrong = bound.clone().login(normal | dict(device_proof="0" * 64))
    assert wrong["device_check"] == "invalid" and wrong["decision"] != "allow"

    # 같은 증명 재사용(재전송) 차단
    s = bound.clone()
    proof = device_proof(secret, normal["user_id"], normal["device_id"], ts)
    assert s.login(normal | dict(device_proof=proof))["device_check"] == "verified"
    assert s.login(normal | dict(device_proof=proof))["device_check"] == "invalid"


def test_device_enrollment_and_reenrollment_after_otp():
    from atoguard.device import device_proof
    from atoguard.service import Scorer
    normal, _ = _known_login()
    uid = normal["user_id"]
    s = Scorer.bootstrap(40, 3, device_key=b"m")
    # 새 기기: 통과하면 그 순간, 추가 인증이면 OTP 통과(verified) 뒤에 기기 키를 한 번 받는다
    t1 = pd.Timestamp(normal["ts"]) + pd.Timedelta(hours=1)
    v = s.login(normal | dict(device_id="new_phone", ts=t1))
    assert v["device_check"] == "new"
    key = v["device_secret"] if v["decision"] == "allow" else s.verified(v["login_id"])["device_secret"]
    assert key and s.verified(v["login_id"])["device_secret"] is None  # 한 번만 내려 줌
    abroad = s.login(normal | dict(device_id="trip_phone", ts=t1 + pd.Timedelta(minutes=30), country="JP",
                                   city="Tokyo", lat=35.68, lon=139.69, ip="88.1.2.3", ip_type="residential"))
    assert abroad["decision"] != "allow" and abroad["device_secret"] is None  # 의심스러운 새 기기는 바로 안 줌
    assert s.verified(abroad["login_id"])["device_secret"]
    t2 = t1 + pd.Timedelta(hours=1)
    again = s.login(normal | dict(device_id="new_phone", ts=t2,
                                  device_proof=device_proof(key, uid, "new_phone", t2)))
    assert again["device_check"] == "verified"
    # 키를 잃은 진짜 사용자: 증명 없이 들어와 추가 인증 → OTP 통과하면 같은 키로 다시 등록
    t3 = t2 + pd.Timedelta(hours=1)
    lost = s.login(normal | dict(device_id="new_phone", ts=t3))
    assert lost["device_check"] == "missing" and lost["decision"] == "step_up"
    assert s.verified(lost["login_id"])["device_secret"] == key


def test_dashboard_spoofed_device_preset_needs_device_proof():
    from pathlib import Path
    from streamlit.testing.v1 import AppTest
    at = AppTest.from_file(str(Path(__file__).parents[1] / "dashboard.py"), default_timeout=180).run()
    next(r for r in at.radio if r.label == "예시").set_value("같은 도시 + 위조 기기").run()
    for signed, want in ((False, "증명 없음"), (True, "기기 증명 확인")):
        next(c for c in at.checkbox if c.label == "진짜 기기의 기기 증명 포함").set_value(signed)
        next(b for b in at.button if b.label == "로그인 판정").click()
        at.run()
        assert not at.exception and any(want in m.value for m in at.markdown), signed


def test_dashboard_signup_reward_checks_phone():
    from pathlib import Path
    from streamlit.testing.v1 import AppTest
    at = AppTest.from_file(str(Path(__file__).parents[1] / "dashboard.py"), default_timeout=180).run()
    next(r for r in at.radio if r.label == "가입 예시").set_value("정상 가입").run()
    next(b for b in at.button if b.label == "가입 판정").click().run()
    for reused, want in ((False, "지급**"), (True, "같은 휴대폰 번호")):
        next(n for n in at.number_input if n.label.startswith("가입 몇 시간")).set_value(30)
        next(c for c in at.checkbox if c.label.startswith("이 번호로 다른 계정")).set_value(reused)
        next(b for b in at.button if b.label == "포인트 사용 판정").click()
        at.run()
        assert not at.exception and any(want in x.value for x in list(at.markdown) + list(at.info)), reused
