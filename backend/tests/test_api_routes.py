"""End-to-end Flask HTTP API tests for blueprints, auth middleware, rate limiting, CORS, and DB persistence."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

from app import create_app
from app.config import (
    AppSettings,
    AuthSettings,
    DatabaseSettings,
    ProfileBudget,
    ReplaySettings,
    WandbSettings,
)
from app.providers.local_provider import LocalArtifactProvider
from app.providers.wandb_provider import WandbArtifactProvider
from infera_core.constants import CLASS_NAMES, SENSOR_ORDER
from infera_core.enums import DeployProfile


def _make_app_settings(
    tmp_path: Path,
    export_dir: Path,
    replay_dir: Path,
    *,
    auth_mode: str = "token",
    admin_token: str | None = "test-admin-secret-token-9876",
    rate_limit: int = 30,
    model_ref: str = "candidate",
    profile: DeployProfile = DeployProfile.STANDARD,
):
    return AppSettings(
        wandb=WandbSettings(
            enabled=False,
            entity="test-entity",
            project="infera",
            artifact_name="infera-model",
            model_ref=model_ref,
            auto_fetch_on_start=False,
            allow_latest=False,
            fallback_enabled=True,
            local_cache_dir=tmp_path / "cache",
            local_artifact_dir=export_dir,
            allowed_refs=("production", "best-validation", "candidate", "staging"),
            api_key="dummy_wandb_credential_must_never_leak",
        ),
        auth=AuthSettings(mode=auth_mode, admin_token=admin_token, rate_limit_per_min=rate_limit),
        replay=ReplaySettings(
            replay_bundle_dir=replay_dir,
            cors_allowed_origins=("http://localhost:5173",),
        ),
        database=DatabaseSettings(
            url=f"sqlite:///{(tmp_path / 'api_state.db').as_posix()}",
            fallback_to_sqlite=True,
            fallback_sqlite_path=tmp_path / "api_fallback.db",
        ),
        budget=ProfileBudget.for_profile(profile),
    )


def test_http_health_datasets_samples_and_previews(tmp_path: Path, dev_bundle_dirs):
    cfg = _make_app_settings(tmp_path, dev_bundle_dirs["export_dir"], dev_bundle_dirs["replay_dir"])
    app = create_app(settings=cfg)
    client = app.test_client()

    try:
        # Root & Render healthz probes
        for probe_path in ("/", "/healthz"):
            pr = client.get(probe_path)
            assert pr.status_code == 200 and pr.get_json()["api_ready"] is True

        # Health endpoint exposes status & budget without any secret leaks
        resp = client.get("/api/v1/health", headers={"Origin": "http://localhost:5173"})
        assert resp.status_code == 200
        assert resp.headers.get("Access-Control-Allow-Origin") == "http://localhost:5173"
        assert resp.headers.get("X-Content-Type-Options") == "nosniff"
        body = resp.get_json()
        assert body["status"] == "ok"
        assert body["api_ready"] is True
        assert body["model_ready"] is True
        assert body["replay_available"] is True
        assert body["database"]["connected"] is True
        dumped = json.dumps(body)
        assert "dummy_wandb_credential_must_never_leak" not in dumped
        assert "test-admin-secret-token-9876" not in dumped

        # Datasets & presets
        ds_resp = client.get("/api/v1/datasets")
        assert ds_resp.status_code == 200
        assert "cmht-exact6" in ds_resp.get_json()["dataset_profiles"]

        pr_resp = client.get("/api/v1/presets")
        assert pr_resp.status_code == 200
        assert "blur" in pr_resp.get_json()["corruption_presets"]["rgb"]
        assert "drop_rgb" in pr_resp.get_json()["quick_masks"]

        # Drives, samples, and sensor status
        drives = client.get("/api/v1/drives").get_json()["drives"]
        assert len(drives) == 2

        samples = client.get("/api/v1/samples?drive_id=drive_dusk_clear_0&limit=3").get_json()
        assert samples["total"] == 6 and len(samples["samples"]) == 3
        sid = samples["samples"][0]["sample_id"]

        detail_resp = client.get(f"/api/v1/samples/{sid}")
        assert detail_resp.status_code == 200
        assert detail_resp.get_json()["previous_sample_id"] is None

        st_resp = client.get(f"/api/v1/samples/{sid}/sensor-status")
        assert st_resp.status_code == 200
        assert st_resp.get_json()["support_tier"] == "exact_six"

        # Multimodal previews
        rgb = client.get(f"/api/v1/samples/{sid}/preview/rgb")
        assert rgb.status_code == 200 and rgb.mimetype == "image/png" and rgb.data.startswith(b"\x89PNG")

        rgb_blur = client.get(f"/api/v1/samples/{sid}/preview/rgb?corruption_type=blur&severity=3")
        assert rgb_blur.status_code == 200 and rgb_blur.data != rgb.data

        th = client.get(f"/api/v1/samples/{sid}/preview/thermal")
        assert th.status_code == 200 and th.mimetype == "image/png" and th.data.startswith(b"\x89PNG")

        radar = client.get(f"/api/v1/samples/{sid}/preview/radar?max_points=10")
        assert radar.status_code == 200 and radar.get_json()["modality"] == "radar_cmht"

        aux = client.get(f"/api/v1/samples/{sid}/preview/imu")
        assert aux.status_code == 200 and aux.get_json()["imu"]["steps"] == 16

        # Unknown / traversal blocked
        assert client.get("/api/v1/samples/missing_sample_xyz").status_code == 404
        assert client.get("/api/v1/samples/..bad_id").status_code == 400
    finally:
        app.extensions["infera"].db_manager.dispose()


def test_http_inference_provenance_recovery_and_evaluation(tmp_path: Path, dev_bundle_dirs):
    cfg = _make_app_settings(tmp_path, dev_bundle_dirs["export_dir"], dev_bundle_dirs["replay_dir"])
    app = create_app(settings=cfg)
    client = app.test_client()

    try:
        sid = "drive_dusk_clear_0_test_0000"

        # 1) Clean baseline inference + persisted run/provenance
        inf_resp = client.post(f"/api/v1/inference/{sid}", json={"mode": "accuracy_first"})
        assert inf_resp.status_code == 200
        inf_data = inf_resp.get_json()
        assert inf_data["decision"] == "ESTIMATE"
        run_id = inf_data["run_id"]

        # Malformed JSON & wrong field types cleanly return HTTP 400
        bad_json = client.post(f"/api/v1/inference/{sid}", data=b"{not-json", content_type="application/json")
        assert bad_json.status_code == 400
        bad_mask = client.post(f"/api/v1/inference/{sid}", json={"failure_mask": ["rgb"]})
        assert bad_mask.status_code == 400

        runs_resp = client.get("/api/v1/runs?limit=10")
        assert runs_resp.status_code == 200
        assert any(r["run_id"] == run_id for r in runs_resp.get_json()["runs"])

        prov_resp = client.get(f"/api/v1/provenance/{run_id}")
        assert prov_resp.status_code == 200
        prov_json = prov_resp.get_json()
        assert len(prov_json["fields"]) == len(CLASS_NAMES)
        assert prov_json["uncertainty_score"] is not None
        assert prov_json["calibration_ref"] is not None

        # 2) Requested availability blackout -> ABSTAIN
        abs_resp = client.post(
            f"/api/v1/inference/{sid}",
            json={"requested_availability_mask": {s: False for s in SENSOR_ORDER}, "compare_baseline": False},
        )
        assert abs_resp.status_code == 200
        abs_data = abs_resp.get_json()
        assert abs_data["decision"] == "ABSTAIN"
        abs_prov = client.get(f"/api/v1/provenance/{abs_data['run_id']}")
        assert abs_prov.status_code == 200
        assert abs_prov.get_json()["abstain_reason"] is not None

        # 3) Recovery simulation + retrieval
        rec_resp = client.post(
            "/api/v1/recovery/simulate",
            json={"faulty_sensor": "rgb", "fault_mode": "MISSING", "outage_start": 1, "outage_end": 3},
        )
        assert rec_resp.status_code == 200
        rec_data = rec_resp.get_json()
        assert rec_data["recovered_steps"] == 4
        assert client.get(f"/api/v1/recovery/{rec_data['sim_id']}").status_code == 200

        # 4) Evaluation dashboard bundle
        ev_resp = client.get("/api/v1/evaluation")
        assert ev_resp.status_code == 200
        ev_data = ev_resp.get_json()
        assert ev_data["metrics"]["macro_f1_supported_classes"] == 0.74
        assert len(ev_data["slices"]["per_drive_metrics"]) == 2
    finally:
        app.extensions["infera"].db_manager.dispose()


def test_http_admin_auth_hotswap_rollback_ratelimit_and_standby(tmp_path: Path, versioned_catalog: Path, dev_bundle_dirs):
    cfg = _make_app_settings(
        tmp_path,
        versioned_catalog,
        dev_bundle_dirs["replay_dir"],
        auth_mode="token",
        admin_token="admin-secret-9999",
        rate_limit=5,
        model_ref="candidate",
    )
    provider = LocalArtifactProvider(versioned_catalog, allow_latest=False)
    app = create_app(settings=cfg, primary_provider=provider, fallback_provider=provider)
    client = app.test_client()

    try:
        assert client.get("/api/v1/models/active").get_json()["active_model"]["version"] == "v1"

        # 1) Unauthorized admin call blocked + audited
        unauth = client.post("/api/v1/admin/models/activate", json={"artifact_name": "infera-model", "reference": "production"})
        assert unauth.status_code == 401
        audit_events = client.get("/api/v1/models/audit").get_json()["events"]
        assert any(ev["status"] == "rejected" for ev in audit_events)

        # 2) Disallowed 'latest' rejected even with valid Bearer token
        headers = {"Authorization": "Bearer admin-secret-9999"}
        bad_ref = client.post("/api/v1/admin/models/activate", json={"reference": "latest"}, headers=headers)
        assert bad_ref.status_code == 400

        # 3) Valid activation to 'production' (v2) then rollback to v1, then empty rollback 409
        ok_act = client.post("/api/v1/admin/models/activate", json={"reference": "production"}, headers=headers)
        assert ok_act.status_code == 200
        assert ok_act.get_json()["active_model"]["version"] == "v2"

        ok_rb = client.post("/api/v1/admin/models/rollback", headers=headers)
        assert ok_rb.status_code == 200
        assert ok_rb.get_json()["active_model"]["version"] == "v1"

        # 4) Empty rollback 409 (request #5 of 5), then request #6 exceeds rate_limit=5 -> HTTP 429 cleanly
        empty_rb = client.post("/api/v1/admin/models/rollback", headers=headers)
        assert empty_rb.status_code == 409
        rate_limited = client.post("/api/v1/admin/models/refresh", headers=headers)
        assert rate_limited.status_code == 429
        assert int(rate_limited.headers.get("Retry-After", "0")) >= 1
    finally:
        app.extensions["infera"].db_manager.dispose()

    # 5) Offline W&B with empty local dir boots gracefully in degraded_unloaded standby & returns 503 on inference
    standby_root = tmp_path / "standby"
    empty_export = standby_root / "no_models"
    empty_export.mkdir(parents=True, exist_ok=True)
    replay_copy = standby_root / "replay"
    shutil.copytree(dev_bundle_dirs["replay_dir"], replay_copy)

    standby_cfg = _make_app_settings(standby_root, empty_export, replay_copy, auth_mode="local_dev", admin_token=None)
    wb_down = WandbArtifactProvider(
        entity="test",
        project="infera",
        artifact_name="infera-model",
        cache_root=standby_root / "empty_cache",
        api_factory=lambda: (_ for _ in ()).throw(ConnectionError("Offline W&B test")),
    )
    standby_app = create_app(settings=standby_cfg, primary_provider=wb_down, fallback_provider=LocalArtifactProvider(empty_export))
    standby_client = standby_app.test_client()
    try:
        h = standby_client.get("/api/v1/health")
        assert h.status_code == 200
        assert h.get_json()["model_ready"] is False
        assert h.get_json()["model_source"] == "degraded_unloaded"

        inf_503 = standby_client.post("/api/v1/inference/drive_dusk_clear_0_test_0000", json={})
        assert inf_503.status_code == 503
        assert inf_503.get_json()["error"] == "model_not_ready"

        # Replay sensor-status still works in standby!
        assert standby_client.get("/api/v1/samples/drive_dusk_clear_0_test_0000/sensor-status").status_code == 200
    finally:
        standby_app.extensions["infera"].db_manager.dispose()


def test_http_auth_register_login_validation_sessions_and_logout(tmp_path: Path, dev_bundle_dirs):
    cfg = _make_app_settings(tmp_path, dev_bundle_dirs["export_dir"], dev_bundle_dirs["replay_dir"])
    app = create_app(settings=cfg)
    client = app.test_client()

    try:
        # 1) Reject malformed signup fields with structured HTTP 400 validation errors
        bad_reg = client.post(
            "/api/v1/auth/register",
            json={
                "full_name": "A",
                "email": "not-an-email",
                "password": "weak",
                "confirm_password": "different",
                "role": "superadmin",
            },
        )
        assert bad_reg.status_code == 400
        bad_body = bad_reg.get_json()
        assert bad_body["error"] == "validation_error"
        for field_key in ("full_name", "email", "password", "confirm_password", "role"):
            assert field_key in bad_body["fields"]

        # 2) Register a new operator cleanly (hash stored in DB, never returned in JSON)
        ok_reg = client.post(
            "/api/v1/auth/register",
            json={
                "full_name": "Ada Lovelace",
                "email": "Ada@Infera.AI",
                "password": "StrongPass9",
                "confirm_password": "StrongPass9",
                "organization": "INFERA QA",
                "role": "operator",
            },
        )
        assert ok_reg.status_code == 201
        reg_data = ok_reg.get_json()
        assert reg_data["authenticated"] is True
        assert reg_data["user"]["email"] == "ada@infera.ai"
        assert "password_hash" not in json.dumps(reg_data)
        tok = reg_data["token"]

        # 3) Duplicate email registration returns HTTP 409 conflict
        dup_reg = client.post(
            "/api/v1/auth/register",
            json={
                "full_name": "Duplicate Ada",
                "email": "ada@infera.ai",
                "password": "StrongPass9",
                "confirm_password": "StrongPass9",
            },
        )
        assert dup_reg.status_code == 409

        # 4) Active DB session verified via /auth/me (both explicit header and HttpOnly JWT cookie)
        assert reg_data["token_type"] == "jwt"
        assert len(tok.split(".")) == 3
        me_ok = client.get("/api/v1/auth/me", headers={"X-Session-Token": tok})
        assert me_ok.status_code == 200
        assert me_ok.get_json()["user"]["full_name"] == "Ada Lovelace"
        assert me_ok.get_json()["token_type"] == "jwt"

        # Cookie-only verification works without X-Session-Token header
        me_cookie_ok = client.get("/api/v1/auth/me")
        assert me_cookie_ok.status_code == 200
        assert me_cookie_ok.get_json()["user"]["email"] == "ada@infera.ai"

        # Tampered JWT signature is rejected cleanly
        hdr_seg, pay_seg, sig_seg = tok.split(".")
        tampered_tok = f"{hdr_seg}.{pay_seg}.{'A' if sig_seg[0] != 'A' else 'B'}{sig_seg[1:]}"
        assert client.get("/api/v1/auth/me", headers={"X-Session-Token": tampered_tok}).status_code == 401

        # 5) Login validation, bad password (401), valid login, and seeded demo operator login (separate client)
        client_two = app.test_client()
        bad_login = client_two.post("/api/v1/auth/login", json={"email": "bad-email", "password": ""})
        assert bad_login.status_code == 400
        assert "email" in bad_login.get_json()["fields"]
        assert "password" in bad_login.get_json()["fields"]

        wrong_pw = client_two.post("/api/v1/auth/login", json={"email": "ada@infera.ai", "password": "WrongPass1"})
        assert wrong_pw.status_code == 401

        demo_login = client_two.post("/api/v1/auth/login", json={"email": "demo@infera.ai", "password": "InferaDemo1"})
        assert demo_login.status_code == 200
        assert demo_login.get_json()["user"]["is_demo"] is True

        # 6) Logout revokes token cleanly and clears cookie
        out_resp = client.post("/api/v1/auth/logout", headers={"X-Session-Token": tok})
        assert out_resp.status_code == 200 and out_resp.get_json()["revoked"] is True
        assert client.get("/api/v1/auth/me", headers={"X-Session-Token": tok}).status_code == 401
        assert client.get("/api/v1/auth/me").status_code == 401
    finally:
        app.extensions["infera"].db_manager.dispose()


def test_http_jwt_expiry_single_location_and_active_cookie_logout(tmp_path: Path, dev_bundle_dirs):
    import base64
    from datetime import datetime, timedelta, timezone
    from sqlalchemy import select
    from app.db.models import UserSessionRecord
    from app.services.auth_service import AuthService

    cfg = _make_app_settings(tmp_path, dev_bundle_dirs["export_dir"], dev_bundle_dirs["replay_dir"])
    app = create_app(settings=cfg)
    container = app.extensions["infera"]

    try:
        # Use separate test clients simulating two different browser locations
        loc_a = app.test_client()
        loc_b = app.test_client()

        # 1) Register Alice from Location A -> inspect HS256 JWT payload claims (exp/iat/sub/jti)
        reg_resp = loc_a.post(
            "/api/v1/auth/register",
            json={
                "full_name": "Alice Session",
                "email": "alice@infera.ai",
                "password": "StrongPass9",
                "confirm_password": "StrongPass9",
                "role": "operator",
            },
        )
        assert reg_resp.status_code == 201
        alice_jwt_a = reg_resp.get_json()["token"]
        payload_b64 = alice_jwt_a.split(".")[1]
        payload = json.loads(base64.urlsafe_b64decode(payload_b64 + "=" * ((-len(payload_b64)) % 4)).decode("utf-8"))
        assert payload["email"] == "alice@infera.ai"
        assert payload["exp"] > payload["iat"]
        assert any("infera_auth_jwt=" in c and "HttpOnly" in c for c in reg_resp.headers.getlist("Set-Cookie"))

        # 2) Single-location enforcement: Location B logs into the same account
        login_b = loc_b.post("/api/v1/auth/login", json={"email": "alice@infera.ai", "password": "StrongPass9"})
        assert login_b.status_code == 200
        login_b_json = login_b.get_json()
        assert login_b_json["revoked_previous_sessions"] >= 1
        assert login_b_json["previous_session_logged_out"] is True
        alice_jwt_b = login_b_json["token"]
        assert alice_jwt_b != alice_jwt_a

        # Location B is valid; Location A's earlier JWT/cookie is now immediately rejected (401)
        assert loc_b.get("/api/v1/auth/me").status_code == 200
        me_a = loc_a.get("/api/v1/auth/me", headers={"X-Session-Token": alice_jwt_a})
        assert me_a.status_code == 401

        # 3) Active cookie rule: Location B STILL has active infera_auth_jwt cookie for Alice;
        #    signing into demo@infera.ai while that cookie is active MUST expire & log out Alice's JWT!
        switch_login = loc_b.post("/api/v1/auth/login", json={"email": "demo@infera.ai", "password": "InferaDemo1"})
        assert switch_login.status_code == 200
        switch_json = switch_login.get_json()
        assert switch_json["previous_session_logged_out"] is True
        demo_jwt = switch_json["token"]

        # Alice's previously active cookie JWT is now expired/revoked even with explicit header
        assert loc_b.get("/api/v1/auth/me", headers={"X-Session-Token": alice_jwt_b}).status_code == 401
        # Meanwhile the newly issued cookie/JWT on loc_b belongs to Demo Operator
        me_demo = loc_b.get("/api/v1/auth/me")
        assert me_demo.status_code == 200
        assert me_demo.get_json()["user"]["email"] == "demo@infera.ai"

        # 4) Session expiry check: backdate DB expires_at -> /auth/me rejects as 401; expired JWT exp rejected
        with container.db_manager.session() as sess:
            rows = sess.scalars(select(UserSessionRecord).where(UserSessionRecord.revoked_at.is_(None))).all()
            assert len(rows) >= 1
            for r in rows:
                r.expires_at = datetime.now(timezone.utc) - timedelta(seconds=5)
        assert loc_b.get("/api/v1/auth/me", headers={"X-Session-Token": demo_jwt}).status_code == 401

        # Also verify cryptographic exp enforcement in AuthService directly
        short_auth = AuthService(
            db_manager=container.db_manager,
            session_ttl_hours=1 / 3600,
            jwt_secret=container.auth_service.jwt_secret,
        )
        expired_res = short_auth.login(email="alice@infera.ai", password="StrongPass9")
        # Force exp in past via decode/verify check with explicit clock or wait 1.1s
        import time

        time.sleep(1.1)
        expired_client = app.test_client()
        exp_resp = expired_client.get("/api/v1/auth/me", headers={"X-Session-Token": expired_res["token"]})
        assert exp_resp.status_code == 401
    finally:
        container.db_manager.dispose()


def test_http_uncertainty_decomposition_model_compare_and_policy_preview(
    tmp_path: Path, dev_bundle_dirs, ensemble_bundle_dirs
):
    from infera_core.health import compute_sensor_health_and_quality
    from infera_core.preprocessing import load_shard_tensors

    # 1) Ensemble BALD + cross-modal motion contradiction checks
    ens_cfg = _make_app_settings(
        tmp_path / "ens", ensemble_bundle_dirs["export_dir"], ensemble_bundle_dirs["replay_dir"]
    )
    ens_app = create_app(settings=ens_cfg)
    ens_client = ens_app.test_client()
    try:
        sid = "drive_dusk_clear_0_test_0000"
        inf_res = ens_client.post(f"/api/v1/inference/{sid}", json={"mode": "accuracy_first"})
        assert inf_res.status_code == 200
        inf_data = inf_res.get_json()
        decomp = inf_data["uncertainty_decomposition"]
        assert decomp["mode"] == "ensemble_bald"
        assert decomp["ensemble_members"] == 2
        assert decomp["epistemic_uncertainty"] is not None
        assert decomp["aleatoric_uncertainty"] is not None
        assert inf_data["sensor_status"]["rgb"]["branch_disagreement"] is not None

        # Compare champion vs candidate + reject disallowed 'latest'
        cmp_ok = ens_client.post(
            "/api/v1/models/compare",
            json={"sample_id": sid, "challenger_ref": "candidate", "failure_mask": {"rgb": True}},
        )
        assert cmp_ok.status_code == 200
        cmp_json = cmp_ok.get_json()
        assert "active" in cmp_json and "challenger" in cmp_json
        assert "gate_deltas" in cmp_json["deltas"]

        cmp_bad = ens_client.post("/api/v1/models/compare", json={"sample_id": sid, "challenger_ref": "latest"})
        assert cmp_bad.status_code == 400

        # Policy preview + subset frontier + ABSTAIN run filtering
        eval_resp = ens_client.get("/api/v1/evaluation")
        assert eval_resp.status_code == 200
        frontier = eval_resp.get_json()["subset_frontier"]["subsets"]
        by_name = {s["mask_name"]: s for s in frontier}
        assert by_name["exact_six"]["mask_bits"] == "111111"
        assert by_name["all_core"]["mask_bits"] == "111000"
        assert by_name["one_core_missing"]["bom_mode"] == "range"

        pol_resp = ens_client.post("/api/v1/evaluation/policy-preview", json={"threshold": 0.65})
        assert pol_resp.status_code == 200
        assert pol_resp.get_json()["threshold"] == 0.65

        ens_client.post(f"/api/v1/inference/{sid}", json={"failure_mask": {s: True for s in SENSOR_ORDER}})
        abstain_runs = ens_client.get("/api/v1/runs?decision=ABSTAIN&limit=10")
        assert abstain_runs.status_code == 200
        assert all(r["decision"] == "ABSTAIN" for r in abstain_runs.get_json()["runs"])

        # Direct physics check: moving GPS/IMU + frozen RGB sets cross_modal_contradiction=True
        raw_t = load_shard_tensors(ensemble_bundle_dirs["replay_dir"] / "samples/drive_dusk_clear_0_test_0000.npz")
        moving_t = {k: v.copy() for k, v in raw_t.items()}
        moving_t["gps_vec"][2] = 12.0
        elig = {f"{s}_sync_grade": "EXACT" for s in SENSOR_ORDER}
        elig.update({f"{s}_delta_ms": 5.0 for s in SENSOR_ORDER})
        elig.update({f"{s}_eligible": True for s in SENSOR_ORDER})
        h_cfg = json.loads((ensemble_bundle_dirs["export_dir"] / "health_thresholds.json").read_text(encoding="utf-8"))
        h_frozen = compute_sensor_health_and_quality(moving_t, elig, h_cfg, prev_tensors=moving_t)
        assert h_frozen["rgb"]["reason"] == "frozen_frame"
        assert h_frozen["rgb"]["cross_modal_contradiction"] is True

        # End-to-end Observe -> Fail RGB (Inferred + History) -> Restore (Revalidated) -> Recovery -> PDF
        obs_resp = ens_client.post(f"/api/v1/inference/{sid}", json={"failure_mask": {}}, headers={"X-Session-Key": "judge-demo"})
        assert obs_resp.status_code == 200
        assert obs_resp.get_json()["situation_summary"]["overall_information_state"] == "OBSERVED"

        fail_resp = ens_client.post(
            f"/api/v1/inference/{sid}",
            json={"failure_mask": {"rgb": True}},
            headers={"X-Session-Key": "judge-demo"},
        )
        assert fail_resp.status_code == 200
        fail_data = fail_resp.get_json()
        assert fail_data["situation_summary"]["overall_information_state"] == "INFERRED"
        assert fail_data["reconstruction"]["has_reconstruction"] is True
        rgb_proxy = fail_data["reconstruction"]["reconstructed_modalities"]["rgb"]
        assert rgb_proxy["information_state"] == "INFERRED"
        assert rgb_proxy["reconstructable"] is True
        assert rgb_proxy["historical_context"]["used"] is True

        restore_resp = ens_client.post(f"/api/v1/inference/{sid}", json={"failure_mask": {}}, headers={"X-Session-Key": "judge-demo"})
        assert restore_resp.status_code == 200
        restore_data = restore_resp.get_json()
        assert restore_data["revalidation"]["has_revalidation"] is True
        assert "rgb" in restore_data["revalidation"]["sensors"]
        assert restore_data["situation_summary"]["overall_information_state"] == "REVALIDATED"
        assert restore_data["sensor_status"]["rgb"]["information_state"] == "REVALIDATED"

        sim_reval = ens_client.post(
            "/api/v1/recovery/simulate",
            json={"faulty_sensor": "rgb", "fault_mode": "MISSING", "outage_start": 1, "outage_end": 3},
        )
        assert sim_reval.status_code == 200
        sim_body = sim_reval.get_json()
        assert sim_body["revalidation_summary"]["revalidated"] is True
        assert sim_body["situation_summary"]["overall_information_state"] == "REVALIDATED"

        pdf_resp = ens_client.get(
            f"/api/v1/report/pdf?sample_id={sid}&run_id={restore_data['run_id']}&sim_id={sim_body['sim_id']}"
        )
        assert pdf_resp.status_code == 200
        assert pdf_resp.mimetype == "application/pdf"
        assert pdf_resp.data[:5] == b"%PDF-"
        assert len(pdf_resp.data) > 20000

        import base64
        import re
        import zlib

        def _extract_pdf_streams(raw_pdf: bytes) -> str:
            parts = []
            for m in re.finditer(rb"stream\r?\n(.*?)endstream", raw_pdf, flags=re.DOTALL):
                chunk = m.group(1).strip()
                if chunk.endswith(b"~>"):
                    chunk = chunk[:-2]
                decoded = None
                try:
                    decoded = zlib.decompress(base64.a85decode(chunk, adobe=False))
                except Exception:
                    try:
                        decoded = zlib.decompress(chunk)
                    except Exception:
                        decoded = chunk
                if decoded:
                    parts.append(decoded.decode("latin1", errors="ignore"))
            raw_ops = "\n".join(parts)
            # Collect PDF string literals across Tj/TJ operators so text matching stays layout-independent
            tokens = [tok.replace(r"\(", "(").replace(r"\)", ")").replace(r"\\", "\\") for tok in re.findall(r"\(([^()]*)\)", raw_ops)]
            return " ".join(tokens) + "\n" + raw_ops

        # Screen-scoped PDFs: Dataset Contracts & Policy, Recovery Timeline, and Model Registry
        policy_pdf = ens_client.get("/api/v1/report/pdf?scope=policy&tau=0.78")
        assert policy_pdf.status_code == 200
        assert policy_pdf.mimetype == "application/pdf"
        assert policy_pdf.data[:5] == b"%PDF-"
        assert "INFERA_Policy_And_Dataset_Audit_Report.pdf" in policy_pdf.headers.get("Content-Disposition", "")
        assert len(policy_pdf.data) > 5000
        policy_text = _extract_pdf_streams(policy_pdf.data)
        assert "Dataset Contracts" in policy_text
        assert "0.78" in policy_text
        assert "Fault Stress Impact" not in policy_text
        assert "Sensor Recovery Hysteresis" not in policy_text

        rec_pdf = ens_client.get(f"/api/v1/report/pdf?scope=recovery&sim_id={sim_body['sim_id']}")
        assert rec_pdf.status_code == 200
        assert rec_pdf.data[:5] == b"%PDF-"
        assert "INFERA_Recovery_Hysteresis_Audit_Report.pdf" in rec_pdf.headers.get("Content-Disposition", "")
        assert len(rec_pdf.data) > 5000
        rec_text = _extract_pdf_streams(rec_pdf.data)
        assert sim_body["sim_id"] in rec_text
        assert "Sensor Recovery Hysteresis" in rec_text

        mdl_pdf = ens_client.get("/api/v1/report/pdf?scope=models&tau=0.78")
        assert mdl_pdf.status_code == 200
        assert mdl_pdf.data[:5] == b"%PDF-"
        assert "INFERA_Model_Registry_Governance_Report.pdf" in mdl_pdf.headers.get("Content-Disposition", "")
        assert len(mdl_pdf.data) > 2500
        mdl_text = _extract_pdf_streams(mdl_pdf.data)
        assert "Model Registry" in mdl_text
        assert "Approved Model Artifact Catalog" in mdl_text
    finally:
        ens_app.extensions["infera"].db_manager.dispose()


def test_http_ai_explainer_schema_gemini_and_fallback(tmp_path: Path, dev_bundle_dirs, monkeypatch):
    import json
    from app.config import LlmSettings

    base_cfg = _make_app_settings(
        tmp_path / "ai_exp", dev_bundle_dirs["export_dir"], dev_bundle_dirs["replay_dir"]
    )
    app_no_key = create_app(settings=base_cfg)
    c1 = app_no_key.test_client()
    try:
        h1 = c1.get("/api/v1/health").get_json()
        assert h1["ai_explainer"]["configured"] is False
        assert h1["ai_explainer"]["provider"] == "local_grounded"

        # 1) Reject empty / malformed explain requests cleanly with HTTP 400
        assert c1.post("/api/v1/explain/ai", json={}).status_code == 400
        assert c1.post("/api/v1/explain/ai", json={"run_id": "nonexistent_run"}).status_code == 400

        # 2) Run RGB failure inference -> invoke /explain/ai in deterministic grounded mode
        sid = "drive_dusk_clear_0_test_0000"
        inf_res = c1.post(f"/api/v1/inference/{sid}", json={"availability_mask": {"rgb": False}}).get_json()
        exp1 = c1.post("/api/v1/explain/ai", json={"inference": inf_res})
        assert exp1.status_code == 200
        b1 = exp1.get_json()
        assert b1["mode"] == "deterministic_grounded"
        assert b1["llm_configured"] is False
        for k in ("headline", "sensor_story", "reconstruction_explained", "safety_recommendation", "cited_metrics"):
            assert b1["explanation"].get(k)
        assert "RGB Camera" in b1["fact_snapshot"]["reconstructed_streams"][0]["sensor"]
    finally:
        app_no_key.extensions["infera"].db_manager.dispose()

    # 3) Test configured Gemini key with strict request header + JSON schema validation + malformed fallback
    llm_cfg = _make_app_settings(
        tmp_path / "ai_exp_llm", dev_bundle_dirs["export_dir"], dev_bundle_dirs["replay_dir"]
    )
    import dataclasses

    llm_cfg = dataclasses.replace(
        llm_cfg,
        llm=LlmSettings(gemini_api_key="AIzaDummySecretValueNeverLeak12345", gemini_model="gemini-2.5-flash"),
    )
    app_llm = create_app(settings=llm_cfg)
    c2 = app_llm.test_client()
    try:
        h2 = c2.get("/api/v1/health").get_json()
        assert h2["ai_explainer"]["configured"] is True
        assert h2["ai_explainer"]["provider"] == "gemini"
        assert "AIzaDummySecret" not in json.dumps(h2)

        sid = "drive_dusk_clear_0_test_0000"
        run_res = c2.post(f"/api/v1/inference/{sid}", json={"availability_mask": {"rgb": False}}).get_json()

        valid_gemini_body = {
            "candidates": [
                {
                    "content": {
                        "parts": [
                            {
                                "text": json.dumps(
                                    {
                                        "headline": "Continuity preserved using Thermal and LiDAR.",
                                        "sensor_story": "RGB camera dropped offline cleanly; surviving streams active.",
                                        "reconstruction_explained": "Shared 2x2 grid inferred from surviving LiDAR and Thermal.",
                                        "safety_recommendation": "Proceed with caution while RGB recovers.",
                                        "cited_metrics": ["H=0.5500", "Thermal IR"],
                                    }
                                )
                            }
                        ]
                    }
                }
            ]
        }

        captured_reqs = []

        class _FakeResp:
            def __init__(self, payload: dict):
                self._raw = json.dumps(payload).encode("utf-8")

            def read(self) -> bytes:
                return self._raw

            def __enter__(self):
                return self

            def __exit__(self, *args):
                return False

        def _fake_urlopen(req, timeout=18):
            captured_reqs.append(req)
            return _FakeResp(valid_gemini_body)

        monkeypatch.setattr("urllib.request.urlopen", _fake_urlopen)
        ok_resp = c2.post("/api/v1/explain/ai", json={"run_id": run_res["run_id"]})
        assert ok_resp.status_code == 200
        ok_json = ok_resp.get_json()
        assert ok_json["mode"] == "gemini_llm"
        assert ok_json["llm_configured"] is True
        assert ok_json["explanation"]["headline"] == "Continuity preserved using Thermal and LiDAR."
        assert "AIza" not in captured_reqs[0].full_url
        assert captured_reqs[0].headers.get("X-goog-api-key") == "AIzaDummySecretValueNeverLeak12345"
        sent_payload = json.loads(captured_reqs[0].data.decode("utf-8"))
        assert sent_payload["generationConfig"]["responseMimeType"] == "application/json"
        assert "responseSchema" in sent_payload["generationConfig"]

        # Invalid schema from LLM should fall back safely & redact any key string
        bad_gemini = {"candidates": [{"content": {"parts": [{"text": json.dumps({"headline": "Partial"})}]}}]}
        monkeypatch.setattr("urllib.request.urlopen", lambda req, timeout=18: _FakeResp(bad_gemini))
        fb_resp = c2.post("/api/v1/explain/ai", json={"run_id": run_res["run_id"]})
        assert fb_resp.status_code == 200
        fb_json = fb_resp.get_json()
        assert fb_json["mode"] == "deterministic_fallback"
        assert fb_json["explanation"]["cited_metrics"]
    finally:
        app_llm.extensions["infera"].db_manager.dispose()
