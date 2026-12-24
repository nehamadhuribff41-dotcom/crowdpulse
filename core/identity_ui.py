"""Streamlit UI module for Face Recognition & Individual Identity Management."""

from __future__ import annotations

from datetime import datetime, timezone
import html
import json
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from config.settings import DEMO_FACES_DIR, IDENTITY_BENCHMARK_PATH, VENUE_SCENARIOS_CSV
from core.database import CrowdDatabase
from core.identity_auth import (
    authenticate_role,
    configure_role_password,
    is_auth_configured,
    permissions_for,
)
from core.identity_crypto import ENCRYPTION_SCHEME
from core.identity_manager import DEFAULT_COSINE_THRESH, IdentityManager, RecognitionFrameResult
from core.people_counter import classify_density_level
from core.ui_helpers import (
    kpi_card,
    plot_identity_robustness_bars,
    plot_recognition_daily_stats,
    plot_recognition_top_participants,
)


_CAT_COLORS = {
    "Student": "#38BDF8",
    "Staff": "#10B981",
    "Organizer": "#A78BFA",
    "Visitor": "#F59E0B",
}


def _esc(val: Any) -> str:
    return html.escape("" if val is None else str(val), quote=True)


def _decode_uploaded_bgr(uploaded_file) -> np.ndarray | None:
    if uploaded_file is None:
        return None
    raw = uploaded_file.getvalue()
    if not raw:
        return None
    buf = np.frombuffer(raw, dtype=np.uint8)
    img = cv2.imdecode(buf, cv2.IMREAD_COLOR)
    return img


def _load_sample_frames() -> dict[str, Path]:
    options: dict[str, Path] = {}
    candidates = [
        ("Group Test Frame (3 Registered + 1 Unknown)", DEMO_FACES_DIR / "group_test_frame.jpg"),
        ("Mixed Crowd Scene (4 Registered + 1 Unknown)", DEMO_FACES_DIR / "scene_mixed_5faces.jpg"),
        ("Dim Low-Light Corridor (3 Registered + 1 Unknown)", DEMO_FACES_DIR / "scene_dim_corridor.jpg"),
        ("Soft-Focus Entry Gate (2 Registered + 1 Unknown)", DEMO_FACES_DIR / "scene_entry_gate_blur.jpg"),
        ("Distant Small Faces CCTV (3 Registered + 1 Unknown)", DEMO_FACES_DIR / "scene_distant_small_faces.jpg"),
        ("Priya Menon — CP-ID-001 (Registered)", DEMO_FACES_DIR / "CP-ID-001.jpg"),
        ("Mei-Ling Zhou — CP-ID-003 (Registered)", DEMO_FACES_DIR / "CP-ID-003.jpg"),
        ("Amara Okafor — CP-ID-005 (Registered)", DEMO_FACES_DIR / "CP-ID-005.jpg"),
        ("Unknown Test Face (Unregistered)", DEMO_FACES_DIR / "unknown_test.jpg"),
    ]
    for label, p in candidates:
        if p.exists():
            options[label] = p
    return options


def _mask_contact(contact: str, can_view: bool) -> str:
    if not contact:
        return "—"
    if can_view:
        return contact
    return "🔒 Restricted (ADMIN)"


def _fmt_ts(val: Any) -> str:
    if val is None or (isinstance(val, float) and np.isnan(val)):
        return "—"
    s = str(val)
    if len(s) >= 19:
        return s[:19].replace("T", " ") + " UTC"
    return s or "—"


def _render_auth_bar(db: CrowdDatabase, id_mgr: IdentityManager) -> tuple[str, dict[str, bool]]:
    if "id_role" not in st.session_state:
        st.session_state["id_role"] = "VIEWER"

    current_role = str(st.session_state["id_role"]).upper()
    perms = permissions_for(current_role)
    auth_cfg = is_auth_configured(db)

    role_color = {"VIEWER": "#94A3B8", "OPERATOR": "#F59E0B", "ADMIN": "#10B981"}.get(current_role, "#94A3B8")
    model_ok = id_mgr.models_ready
    model_color = "#10B981" if model_ok else "#EF4444"
    model_label = "YuNet + SFace 128-D READY" if model_ok else "Models Unavailable"

    st.markdown(
        f"""
        <div style="display:flex;flex-wrap:wrap;gap:10px;align-items:center;justify-content:space-between;
                    background:rgba(15,23,42,0.82);border:1px solid rgba(148,163,184,0.22);
                    border-radius:10px;padding:10px 14px;margin-bottom:10px;">
          <div style="display:flex;flex-wrap:wrap;gap:8px;align-items:center;">
            <span class="cp-badge" style="background:{role_color}22;color:{role_color};border:1px solid {role_color}66;">
              ROLE: {current_role}
            </span>
            <span class="cp-badge" style="background:{model_color}22;color:{model_color};border:1px solid {model_color}66;">
              {model_label}
            </span>
            <span class="cp-badge" style="background:#00E5FF18;color:#00E5FF;border:1px solid #00E5FF55;">
              {id_mgr.gallery_size} Encrypted Profiles
            </span>
            <span style="font-size:0.75rem;color:#94A3B8;">
              At-rest: <code>{ENCRYPTION_SCHEME}</code>
            </span>
          </div>
          <div style="font-size:0.75rem;color:#F59E0B;font-weight:700;">
            🧪 DEMO MODE — 15 synthetic fictional profiles (no real person data)
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if not model_ok and id_mgr.init_error:
        st.warning(f"Face model notice: {id_mgr.init_error}")

    with st.expander("🔐 Role-Based Access Control (RBAC) — Sign In / First-Run Setup", expanded=False):
        c1, c2 = st.columns([1.2, 1.0])
        with c1:
            if current_role != "VIEWER":
                st.success(f"Signed in as **{current_role}**. You have {'full administrative' if current_role == 'ADMIN' else 'operator monitoring'} permissions.")
                if st.button("Sign Out (Return to VIEWER)", key="id_logout_btn"):
                    st.session_state["id_role"] = "VIEWER"
                    st.rerun()
            else:
                st.markdown("**Sign In to Unlock Protected Data & Actions**")
                with st.form("id_login_form", clear_on_submit=True):
                    target_role = st.selectbox("Select Role", ["OPERATOR", "ADMIN"], key="id_login_role")
                    pw = st.text_input("Passphrase", type="password", key="id_login_pw")
                    submitted = st.form_submit_button("Sign In", type="primary")
                    if submitted:
                        if not auth_cfg[target_role]:
                            st.error(f"No {target_role} passphrase is configured yet. Use First-Run Setup on the right.")
                        elif authenticate_role(db, target_role, pw):
                            st.session_state["id_role"] = target_role
                            st.toast(f"Authenticated as {target_role}.")
                            st.rerun()
                        else:
                            st.error("Invalid passphrase.")

        with c2:
            if not auth_cfg["ADMIN"] or current_role == "ADMIN":
                st.markdown("**Configure Role Passphrase** (stored as salted PBKDF2-SHA256)")
                with st.form("id_setup_form", clear_on_submit=True):
                    setup_role = st.selectbox("Role to Configure", ["ADMIN", "OPERATOR"], key="id_setup_role")
                    new_pw = st.text_input("New Passphrase (min 6 chars)", type="password", key="id_setup_pw")
                    confirm_pw = st.text_input("Confirm Passphrase", type="password", key="id_setup_pw2")
                    set_btn = st.form_submit_button("Save Passphrase")
                    if set_btn:
                        if new_pw != confirm_pw:
                            st.error("Passphrases do not match.")
                        else:
                            ok, msg = configure_role_password(db, setup_role, new_pw)
                            if ok:
                                st.success(msg)
                            else:
                                st.error(msg)
            else:
                st.markdown("**Role Permissions Matrix**")
                st.dataframe(
                    pd.DataFrame(
                        [
                            {"Role": "VIEWER", "Aggregates & Demo": "✅", "DB Logging & Search": "❌", "Contact PII / Edit / Revoke": "❌"},
                            {"Role": "OPERATOR", "Aggregates & Demo": "✅", "DB Logging & Search": "✅", "Contact PII / Edit / Revoke": "❌"},
                            {"Role": "ADMIN", "Aggregates & Demo": "✅", "DB Logging & Search": "✅", "Contact PII / Edit / Revoke": "✅"},
                        ]
                    ),
                    width="stretch",
                    hide_index=True,
                )

    return current_role, perms


def _render_live_recognition(
    db: CrowdDatabase,
    id_mgr: IdentityManager,
    last_res: Any,
    role: str,
    perms: dict[str, bool],
) -> None:
    st.markdown("#### A. Live Face Recognition & Smart Crowd Integration")
    st.caption(
        "Green box = registered consenting individual (Name, Person ID, match confidence). "
        "Yellow box = Unknown. Total crowd count fuses face detections with CrowdPulse body/zone counts so occluded faces are never missed."
    )

    sample_map = _load_sample_frames()
    locs_df = db.list_locations()
    gate_ids = locs_df["location_id"].tolist() if (not locs_df.empty and "location_id" in locs_df.columns) else ["LOC-G1", "LOC-G2", "LOC-G3"]

    c_ctrl, c_view = st.columns([1.0, 1.55])
    frame_bgr: np.ndarray | None = None
    is_demo_frame = 0

    with c_ctrl:
        input_mode = st.radio(
            "Camera / Input Source",
            ["Sample Synthetic Frame", "Upload Image", "Webcam Snapshot"],
            key="id_rec_input_mode",
        )
        if input_mode == "Sample Synthetic Frame":
            if sample_map:
                chosen_lbl = st.selectbox("Synthetic Test Frame", list(sample_map.keys()), key="id_sample_sel")
                frame_bgr = cv2.imread(str(sample_map[chosen_lbl]))
                is_demo_frame = 1
            else:
                st.warning("No synthetic test frames found in `data/demo_faces/`.")
        elif input_mode == "Upload Image":
            up = st.file_uploader("Upload JPG/PNG Frame", type=["jpg", "jpeg", "png"], key="id_rec_upload")
            frame_bgr = _decode_uploaded_bgr(up)
        else:
            cam_snap = st.camera_input("Capture Webcam Frame", key="id_rec_cam")
            frame_bgr = _decode_uploaded_bgr(cam_snap)

        cam_id = st.selectbox("Camera ID", ["CAM-ID-01", "CAM-ID-02", "CAM-GATE-N", "CAM-GATE-S"], key="id_rec_cam_id")
        thresh = st.slider("Cosine Match Threshold", 0.25, 0.70, float(id_mgr.cosine_threshold), 0.01, key="id_rec_thresh")
        id_mgr.cosine_threshold = thresh

        rec_ee = st.checkbox(
            "Record Entry/Exit Event (for matched faces)",
            value=False,
            disabled=not perms["run_live_recognition"],
            key="id_rec_ee",
        )
        ec1, ec2 = st.columns(2)
        gate_dir = ec1.selectbox("Direction", ["IN", "OUT"], disabled=not (rec_ee and perms["run_live_recognition"]), key="id_rec_dir")
        gate_id = ec2.selectbox("Gate ID", gate_ids, disabled=not (rec_ee and perms["run_live_recognition"]), key="id_rec_gate")

        log_active = perms["run_live_recognition"]
        if not log_active:
            st.info("Preview mode active (`VIEWER`). Sign in as `OPERATOR` or `ADMIN` to persist detections and entry/exit logs.")

        run_btn = st.button("▶ Run Face Recognition", type="primary", width="stretch", disabled=(frame_bgr is None or not id_mgr.models_ready))

    if run_btn and frame_bgr is not None:
        with st.spinner("Detecting faces and matching encrypted SFace 128-D embeddings..."):
            res = id_mgr.recognize_frame(
                frame_bgr,
                camera_id=cam_id,
                log_to_db=log_active,
                record_entry_exit=(rec_ee and log_active),
                gate_direction=gate_dir,
                gate_id=gate_id,
                is_demo=is_demo_frame,
            )
            st.session_state["id_last_result"] = res
            st.session_state["id_last_meta"] = {
                "camera_id": cam_id,
                "logged": log_active,
                "ts": datetime.now(timezone.utc).strftime("%H:%M:%S UTC"),
            }
    elif "id_last_result" not in st.session_state and id_mgr.models_ready:
        default_group = DEMO_FACES_DIR / "group_test_frame.jpg"
        if default_group.exists():
            gimg = cv2.imread(str(default_group))
            if gimg is not None:
                res = id_mgr.recognize_frame(gimg, camera_id="CAM-ID-01", log_to_db=False, is_demo=1)
                st.session_state["id_last_result"] = res
                st.session_state["id_last_meta"] = {
                    "camera_id": "CAM-ID-01",
                    "logged": False,
                    "ts": "Initial synthetic preview (not logged)",
                }

    res_obj: RecognitionFrameResult | None = st.session_state.get("id_last_result")
    meta = st.session_state.get("id_last_meta", {})

    with c_view:
        if res_obj is not None:
            rgb = cv2.cvtColor(res_obj.annotated_bgr, cv2.COLOR_BGR2RGB)
            lat_txt = f" • ⚡ {res_obj.latency_ms:.1f} ms" if getattr(res_obj, "latency_ms", 0) > 0 else ""
            st.image(
                rgb,
                caption=(
                    f"Camera: {meta.get('camera_id', 'CAM-ID-01')} • "
                    f"Faces: {res_obj.total_faces} ({res_obj.registered_count} green / {res_obj.unknown_count} yellow){lat_txt} • "
                    f"{'Logged to SQLite' if meta.get('logged') else 'Preview Only'} • {meta.get('ts', '')}"
                ),
                width="stretch",
            )
        else:
            st.info("Select or capture an image and click **Run Face Recognition**.")

    # Smart Crowd-Counting Integration Strip
    st.markdown("---")
    st.markdown("##### Smart Crowd-Counting Integration (Face Recognition + Venue Crowd Detection)")
    locs_now = db.list_locations()
    total_in = int(locs_now["total_in"].sum()) if (not locs_now.empty and "total_in" in locs_now.columns) else 0
    total_out = int(locs_now["total_out"].sum()) if (not locs_now.empty and "total_out" in locs_now.columns) else 0
    total_cap = int(locs_now["max_capacity"].sum()) if (not locs_now.empty and "max_capacity" in locs_now.columns) else 225
    base_crowd = int(last_res.summary["total_count"]) if (last_res is not None and hasattr(last_res, "summary")) else 0
    analytics = db.get_recognition_analytics()

    f_tot = res_obj.total_faces if res_obj else 0
    f_reg = res_obj.registered_count if res_obj else 0
    f_unk = res_obj.unknown_count if res_obj else 0
    fused_crowd = max(base_crowd, f_tot)
    dens_pct = (fused_crowd / max(1, total_cap)) * 100.0
    dens_level, dens_color = classify_density_level(dens_pct)

    m1, m2, m3, m4 = st.columns(4)
    m1.markdown(kpi_card("Detected Faces", f"{f_tot}", "Current frame (YuNet)", "#00E5FF"), unsafe_allow_html=True)
    m2.markdown(kpi_card("Registered Matched", f"{f_reg}", "Green bbox (SFace)", "#10B981"), unsafe_allow_html=True)
    m3.markdown(kpi_card("Unknown Faces", f"{f_unk}", "Yellow bbox (unmatched)", "#FACC15"), unsafe_allow_html=True)
    m4.markdown(kpi_card("Unique Visitors", f"{analytics['unique_visitors']}", f"+{res_obj.new_unique_visitors if res_obj else 0} new (deduped)", "#A78BFA"), unsafe_allow_html=True)

    m5, m6, m7, m8 = st.columns(4)
    m5.markdown(kpi_card("Current Crowd", f"{fused_crowd}", "Fused (includes hidden faces)", "#38BDF8"), unsafe_allow_html=True)
    m6.markdown(kpi_card("Total Entries (IN)", f"{total_in}", "Across all venue gates", "#10B981"), unsafe_allow_html=True)
    m7.markdown(kpi_card("Total Exits (OUT)", f"{total_out}", f"Gate net: {total_in - total_out:+d}", "#F59E0B"), unsafe_allow_html=True)
    m8.markdown(kpi_card("Crowd Density", f"{dens_level}", f"{dens_pct:.0f}% of {total_cap} cap", dens_color), unsafe_allow_html=True)

    if res_obj and res_obj.matches:
        st.markdown("**Frame Detection Breakdown**")
        rows = [
            {
                "#": m.face_index,
                "Status": "REGISTERED" if m.is_registered else "UNKNOWN",
                "Person ID": m.person_id or "—",
                "Name": m.full_name,
                "Category": m.category,
                "Confidence": f"{m.match_confidence * 100:.1f}%",
                "Track ID": m.track_id,
                "New Visitor Today": "Yes" if m.is_new_visitor else "No (deduped)",
            }
            for m in res_obj.matches
        ]
        st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)


def _render_registered_individuals(
    db: CrowdDatabase,
    id_mgr: IdentityManager,
    role: str,
    perms: dict[str, bool],
) -> None:
    st.markdown("#### B. Registered Individuals & Consent Management")
    fc1, fc2 = st.columns([1.2, 2.0])
    cat_filter = fc1.selectbox("Category Filter", ["ALL", "Student", "Staff", "Visitor", "Organizer"], key="id_reg_cat")
    name_filter = fc2.text_input("Filter by Name or Person ID", placeholder="e.g. CP-ID-001 or Priya", key="id_reg_q")

    df = db.list_persons(only_active=True, category=cat_filter)
    if name_filter.strip() and not df.empty:
        q = name_filter.strip().lower()
        df = df[
            df["person_id"].str.lower().str.contains(q, na=False)
            | df["full_name"].str.lower().str.contains(q, na=False)
        ]

    st.caption(f"Showing **{len(df)}** registered active individual(s). Contact details visible to `ADMIN` only.")

    # Admin-gated management forms
    if perms["manage_identities"]:
        a1, a2, a3 = st.tabs(["➕ Register New Individual", "✏️ Update Authorized Info", "🗑️ Revoke Consent & Delete"])
        with a1:
            with st.form("id_add_person_form", clear_on_submit=True):
                r1, r2, r3 = st.columns(3)
                new_pid = r1.text_input("Unique Person ID *", placeholder="CP-ID-016")
                new_name = r2.text_input("Full Name *", placeholder="Full Name")
                new_age = r3.number_input("Age", min_value=1, max_value=110, value=25, step=1)
                r4, r5, r6 = st.columns(3)
                new_cat = r4.selectbox("Category", ["Student", "Staff", "Visitor", "Organizer"])
                new_status = r5.selectbox("Initial Entry Status", ["OUTSIDE", "INSIDE"])
                new_contact = r6.text_input("Authorized Contact (optional)", placeholder="name@example.invalid")
                up_photo = st.file_uploader("Profile Photograph (clear front-facing JPG/PNG) *", type=["jpg", "jpeg", "png"], key="id_add_photo")
                consent_note = st.text_input("Consent Record Reference", value="Signed digital opt-in form")
                consent_ok = st.checkbox("I confirm explicit informed consent has been granted for biometric enrollment.")
                submit_add = st.form_submit_button("Register Individual", type="primary")
                if submit_add:
                    img = _decode_uploaded_bgr(up_photo)
                    if img is None:
                        st.error("Please upload a clear face photograph.")
                    else:
                        res = id_mgr.register_person(
                            person_id=new_pid,
                            full_name=new_name,
                            image_bgr=img,
                            category=new_cat,
                            age=int(new_age),
                            contact_info=new_contact,
                            entry_status=new_status,
                            consent_confirmed=consent_ok,
                            consent_note=consent_note,
                            recorded_by=role,
                            is_demo=0,
                        )
                        if res["ok"]:
                            st.success(f"Registered **{res['full_name']} ({res['person_id']})** with encrypted SFace 128-D template.")
                            st.rerun()
                        else:
                            st.error(res["error"])

        with a2:
            if df.empty:
                st.info("No matching individuals to update.")
            else:
                sel_uid = st.selectbox(
                    "Select Individual to Update",
                    df["person_id"].tolist(),
                    format_func=lambda pid: f"{pid} — {df.loc[df['person_id'] == pid, 'full_name'].values[0]}",
                    key="id_upd_sel",
                )
                row_u = df.loc[df["person_id"] == sel_uid].iloc[0]
                with st.form("id_upd_person_form"):
                    u1, u2, u3 = st.columns(3)
                    u_name = u1.text_input("Full Name", value=str(row_u["full_name"]))
                    u_age = u2.number_input("Age", min_value=1, max_value=110, value=int(row_u["age"]) if pd.notna(row_u["age"]) else 25)
                    cats = ["Student", "Staff", "Visitor", "Organizer"]
                    u_cat = u3.selectbox("Category", cats, index=cats.index(str(row_u["category"])) if str(row_u["category"]) in cats else 2)
                    u4, u5 = st.columns(2)
                    u_contact = u4.text_input("Authorized Contact", value=str(row_u["contact_info"] or ""))
                    statuses = ["INSIDE", "OUTSIDE"]
                    u_status = u5.selectbox("Entry Status", statuses, index=statuses.index(str(row_u["entry_status"])) if str(row_u["entry_status"]) in statuses else 1)
                    if st.form_submit_button("Save Updates", type="primary"):
                        db.update_person_info(sel_uid, u_name, int(u_age), u_cat, u_contact, u_status)
                        id_mgr.reload_gallery()
                        st.success(f"Updated **{sel_uid}**.")
                        st.rerun()

        with a3:
            if df.empty:
                st.info("No individuals available.")
            else:
                sel_del = st.selectbox(
                    "Select Individual for Consent Withdrawal",
                    df["person_id"].tolist(),
                    format_func=lambda pid: f"{pid} — {df.loc[df['person_id'] == pid, 'full_name'].values[0]}",
                    key="id_del_sel",
                )
                confirm_del = st.checkbox(
                    "Confirm permanent deletion of encrypted biometric embedding and profile record.",
                    key="id_del_confirm",
                )
                if st.button("Revoke Consent & Erase Biometrics", type="primary", disabled=not confirm_del, key="id_del_btn"):
                    id_mgr.revoke_consent_and_delete(sel_del, recorded_by=role, delete_person=True)
                    st.warning(f"Consent withdrawn and biometric data erased for **{sel_del}**.")
                    st.rerun()
    else:
        st.info("🔒 Registration, profile updates, and consent withdrawal/deletion require **ADMIN** role (open the RBAC expander above).")

    st.markdown("---")
    if df.empty:
        st.info("No registered profiles match the current filter.")
        return

    cols_per_row = 3
    records = df.to_dict(orient="records")
    for i in range(0, len(records), cols_per_row):
        cols = st.columns(cols_per_row)
        for col, rec in zip(cols, records[i : i + cols_per_row]):
            with col:
                cc = _CAT_COLORS.get(str(rec["category"]), "#94A3B8")
                in_col = "#10B981" if rec["entry_status"] == "INSIDE" else "#64748B"
                photo_p = Path(str(rec.get("photo_path") or ""))
                with st.container(border=True):
                    pcol, icol = st.columns([0.92, 1.98])
                    with pcol:
                        if photo_p.exists():
                            st.image(str(photo_p), width="stretch")
                        else:
                            st.markdown(
                                "<div style='height:90px;display:flex;align-items:center;justify-content:center;"
                                "background:#1E293B;border-radius:8px;color:#64748B;font-size:1.5rem;'>👤</div>",
                                unsafe_allow_html=True,
                            )
                    with icol:
                        st.markdown(
                            f"<div style='font-weight:800;font-size:0.93rem;color:#F8FAFC;line-height:1.25;'>{_esc(rec['full_name'])}</div>"
                            f"<div style='font-size:0.74rem;color:#00E5FF;font-family:monospace;margin-top:1px;'>{_esc(rec['person_id'])}</div>"
                            f"<div style='margin-top:5px;display:flex;gap:4px;flex-wrap:nowrap;align-items:center;'>"
                            f"<span class='cp-badge' style='background:{cc}22;color:{cc};border:1px solid {cc}66;font-size:0.60rem;padding:2px 6px;white-space:nowrap;'>{_esc(rec['category'])}</span>"
                            f"<span class='cp-badge' style='background:{in_col}22;color:{in_col};border:1px solid {in_col}66;font-size:0.60rem;padding:2px 6px;white-space:nowrap;'>{_esc(rec['entry_status'])}</span>"
                            f"</div>",
                            unsafe_allow_html=True,
                        )
                    age_txt = str(int(rec["age"])) if pd.notna(rec.get("age")) else "—"
                    bio_txt = "Encrypted" if int(rec.get("has_biometric", 0)) == 1 else "Erased"
                    st.markdown(
                        f"<div style='font-size:0.74rem;color:#CBD5E1;margin-top:4px;'>"
                        f"Age: <strong>{age_txt}</strong> &bull; Visits: <strong>{int(rec['total_visits'])}</strong> &bull; Bio: <strong>{bio_txt}</strong><br>"
                        f"Registered: {_esc(rec['registration_date'])} &bull; Last: {_esc(_fmt_ts(rec.get('last_seen')))}<br>"
                        f"Contact: {_esc(_mask_contact(str(rec.get('contact_info') or ''), perms['view_contact_pii']))}"
                        f"</div>",
                        unsafe_allow_html=True,
                    )


def _render_individual_search(
    db: CrowdDatabase,
    id_mgr: IdentityManager,
    role: str,
    perms: dict[str, bool],
) -> None:
    st.markdown("#### C. Search Individual (ID, Name, or Consented Face Image)")
    if not perms["view_profiles"]:
        st.warning("🔒 Individual profile retrieval is restricted. Sign in as **OPERATOR** or **ADMIN** via the RBAC bar above (contact details require **ADMIN**).")
        return

    sm1, sm2 = st.tabs(["🔎 Search by Person ID / Name", "📸 Search by Face Image"])
    selected_pid: str | None = None

    with sm1:
        q = st.text_input("Enter Person ID, Name, or Category", value="CP-ID-001", key="id_search_text")
        if q.strip():
            hits = db.search_persons(q.strip())
            if hits.empty:
                st.info("No matching registered individual found.")
            else:
                st.dataframe(
                    hits[["person_id", "full_name", "category", "entry_status", "total_visits", "last_seen"]],
                    width="stretch",
                    hide_index=True,
                )
                selected_pid = st.selectbox(
                    "Open Full Permitted Profile",
                    hits["person_id"].tolist(),
                    format_func=lambda pid: f"{pid} — {hits.loc[hits['person_id'] == pid, 'full_name'].values[0]}",
                    key="id_search_pick",
                )

    with sm2:
        sample_opts = {
            "Upload Custom Image": None,
            "Sample: Priya Menon (CP-ID-001)": DEMO_FACES_DIR / "CP-ID-001.jpg",
            "Sample: Amara Okafor (CP-ID-005)": DEMO_FACES_DIR / "CP-ID-005.jpg",
            "Sample: Unknown Face": DEMO_FACES_DIR / "unknown_test.jpg",
        }
        src_choice = st.selectbox("Face Query Source", list(sample_opts.keys()), key="id_face_q_src")
        query_bgr: np.ndarray | None = None
        if sample_opts[src_choice] is None:
            up_q = st.file_uploader("Upload Query Face Image", type=["jpg", "jpeg", "png"], key="id_face_q_up")
            query_bgr = _decode_uploaded_bgr(up_q)
        else:
            p = sample_opts[src_choice]
            if p and p.exists():
                query_bgr = cv2.imread(str(p))

        if st.button("Match Face Against Encrypted Database", type="primary", disabled=(query_bgr is None or not id_mgr.models_ready), key="id_face_q_btn"):
            res = id_mgr.search_by_face_image(query_bgr, top_k=5)
            st.session_state["id_face_search_res"] = res

        fres = st.session_state.get("id_face_search_res")
        if fres:
            if not fres["ok"]:
                st.error(fres["error"])
            elif not fres["matches"]:
                st.info("No active registered face profiles to match.")
            else:
                mdf = pd.DataFrame(fres["matches"])
                mdf["similarity_pct"] = (mdf["similarity"] * 100).round(1).astype(str) + "%"
                st.dataframe(mdf[["person_id", "full_name", "category", "similarity_pct", "matched"]], width="stretch", hide_index=True)
                best = fres["matches"][0]
                if best["matched"]:
                    st.success(f"Match found: **{best['full_name']} ({best['person_id']})** — {best['similarity'] * 100:.1f}% cosine similarity.")
                    selected_pid = best["person_id"]
                else:
                    st.warning(f"No match above threshold ({id_mgr.cosine_threshold:.3f}). Best candidate similarity: {best['similarity'] * 100:.1f}% (classified as **Unknown**).")

    if selected_pid:
        profile = db.get_person_full_profile(selected_pid)
        if profile:
            st.markdown("---")
            st.markdown(f"##### Authorized Profile — {profile['full_name']} ({profile['person_id']})")
            pc1, pc2 = st.columns([0.9, 2.2])
            with pc1:
                pp = Path(str(profile.get("photo_path") or ""))
                if pp.exists():
                    st.image(str(pp), caption=profile["person_id"], width="stretch")
                else:
                    st.info("No profile photograph stored.")
            with pc2:
                st.markdown(
                    f"""
                    <div class="cp-panel">
                      <div style="font-size:1.1rem;font-weight:800;color:#F8FAFC;">{_esc(profile['full_name'])}
                        <span style="color:#00E5FF;font-family:monospace;font-size:0.9rem;">({_esc(profile['person_id'])})</span>
                      </div>
                      <div style="font-size:0.84rem;color:#CBD5E1;margin-top:6px;line-height:1.65;">
                        <strong>Category:</strong> {_esc(profile['category'])} &nbsp;|&nbsp;
                        <strong>Age:</strong> {_esc(profile['age'] if profile['age'] is not None else '—')} &nbsp;|&nbsp;
                        <strong>Status:</strong> {_esc(profile['entry_status'])}<br>
                        <strong>Total Visits:</strong> {int(profile['total_visits'])} &nbsp;|&nbsp;
                        <strong>Registered:</strong> {_esc(profile['registration_date'])}<br>
                        <strong>First Detection:</strong> {_esc(_fmt_ts(profile.get('first_detection')))}<br>
                        <strong>Last Detection:</strong> {_esc(_fmt_ts(profile.get('last_detection')))}<br>
                        <strong>Authorized Contact:</strong> {_esc(_mask_contact(str(profile.get('contact_info') or ''), perms['view_contact_pii']))}<br>
                        <strong>Biometric Security:</strong> <code>{_esc(profile.get('encryption_scheme') or 'ERASED')}</code>
                      </div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

            ht1, ht2, ht3 = st.tabs(["🚪 Entry / Exit History", "🧾 Recognition History", "✅ Consent Records"])
            with ht1:
                ee_df = profile["entry_exit_history"]
                if ee_df.empty:
                    st.info("No entry/exit records yet.")
                else:
                    st.dataframe(ee_df, width="stretch", hide_index=True)
            with ht2:
                rh_df = profile["recognition_history"]
                if rh_df.empty:
                    st.info("No recognition events recorded yet.")
                else:
                    st.dataframe(rh_df, width="stretch", hide_index=True)
            with ht3:
                ch_df = profile["consent_history"]
                if ch_df.empty:
                    st.info("No consent audit records found.")
                else:
                    st.dataframe(ch_df, width="stretch", hide_index=True)


def _render_recognition_analytics(db: CrowdDatabase) -> None:
    st.markdown("#### D. Recognition Analytics & Model Benchmarks")
    analytics = db.get_recognition_analytics()

    # Spacious 2x3 KPI grid so labels and subtitles never clip at 1280px
    r1_1, r1_2, r1_3 = st.columns(3)
    r1_1.markdown(kpi_card("Recognized Events", f"{analytics['total_recognized']}", "Total matched identity hits", "#10B981"), unsafe_allow_html=True)
    r1_2.markdown(kpi_card("Unknown Detections", f"{analytics['unknown_detections']}", "Unregistered face detections", "#FACC15"), unsafe_allow_html=True)
    r1_3.markdown(kpi_card("Unique Matched", f"{analytics['unique_recognized']}", "Distinct recognized identities", "#00E5FF"), unsafe_allow_html=True)

    r2_1, r2_2, r2_3 = st.columns(3)
    r2_1.markdown(kpi_card("Unique Visitors", f"{analytics['unique_visitors']}", "Deduplicated visitor tracks", "#A78BFA"), unsafe_allow_html=True)
    r2_2.markdown(kpi_card("Inside Venue Now", f"{analytics['currently_inside']}", "Entry status: INSIDE", "#38BDF8"), unsafe_allow_html=True)
    r2_3.markdown(kpi_card("Registered Profiles", f"{analytics['registered_total']}", "Active consented templates", "#F59E0B"), unsafe_allow_html=True)

    st.markdown("<div style='height:10px;'></div>", unsafe_allow_html=True)
    ch1, ch2 = st.columns(2)
    ch1.plotly_chart(plot_recognition_top_participants(analytics["top_participants"]), width="stretch")
    ch2.plotly_chart(plot_recognition_daily_stats(analytics["daily_stats"]), width="stretch")

    st.markdown("---")
    bc1, bc2 = st.columns([1.0, 1.6])
    with bc1:
        st.markdown("**Registered Category Breakdown**")
        cat_df = analytics["categories"]
        if not cat_df.empty:
            fig_cat = go.Figure(
                go.Bar(
                    x=cat_df["category"],
                    y=cat_df["count"],
                    marker_color=[_CAT_COLORS.get(c, "#94A3B8") for c in cat_df["category"]],
                    text=cat_df["count"],
                    textposition="auto",
                )
            )
            fig_cat.update_layout(
                height=240,
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(11,18,33,0.72)",
                font=dict(color="#CBD5E1", size=11),
                margin=dict(l=36, r=16, t=20, b=36),
                xaxis=dict(gridcolor="rgba(148,163,184,0.14)"),
                yaxis=dict(gridcolor="rgba(148,163,184,0.14)"),
            )
            st.plotly_chart(fig_cat, width="stretch")
        else:
            st.info("No category data yet.")
    with bc2:
        st.markdown("**Most Frequently Detected Participants**")
        if analytics["top_participants"].empty:
            st.info("No recognition events recorded yet.")
        else:
            st.dataframe(analytics["top_participants"], width="stretch", hide_index=True)

    # Quantitative Biometric Stress-Test Benchmark & Multi-Venue Reference Dataset
    if IDENTITY_BENCHMARK_PATH.exists():
        st.markdown("---")
        st.markdown("##### Quantitative Biometric Benchmark (Synthetic Stress-Test Dataset)")
        try:
            bm = json.loads(IDENTITY_BENCHMARK_PATH.read_text(encoding="utf-8"))
            bs = bm["summary"]
            sp = bm.get("matching_speed_benchmark", {})
            sp_1k = sp.get("N=1000", {})
            b1, b2, b3, b4 = st.columns(4)
            b1.markdown(kpi_card("Rank-1 Accuracy", f"{bs['rank1_accuracy_pct']:.1f}%", f"{bs['total_probes']} CCTV probes", "#10B981"), unsafe_allow_html=True)
            b2.markdown(kpi_card("Detection Rate", f"{bs['detection_rate_pct']:.1f}%", f"Avg {bs['avg_inference_ms']:.1f} ms/face", "#00E5FF"), unsafe_allow_html=True)
            b3.markdown(kpi_card("Separation Margin", f"{bs['separation_margin']:.2f}", f"Gen {bs['mean_genuine_sim']:.2f} vs Imp {bs['mean_impostor_sim']:.2f}", "#A78BFA"), unsafe_allow_html=True)
            b4.markdown(
                kpi_card(
                    "BLAS 1:N Speedup",
                    f"{sp_1k.get('speedup_x', 0):.0f}×",
                    f"N=1000: {sp_1k.get('vectorized_blas_ms', 0):.3f} ms",
                    "#38BDF8",
                ),
                unsafe_allow_html=True,
            )
            st.plotly_chart(plot_identity_robustness_bars(bm.get("perturbations", {})), width="stretch")
            st.caption(
                f"Calibrated default threshold: **{bm['models']['default_cosine_threshold']:.2f}** • "
                f"TAR @ default: **{bs['tar_at_default_pct']:.1f}%** • "
                f"FAR @ default: **{bs['far_at_default_pct']:.1f}%** • "
                f"EER: **{bs['eer_pct']:.2f}%** (at {bs['eer_threshold']:.3f}) • "
                f"Unknown fixture max sim: **{bs['unknown_max_sim']:.3f}** • Synthetic portraits only."
            )
        except Exception as exc:
            st.warning(f"Could not read biometric benchmark report: {exc}")

    if VENUE_SCENARIOS_CSV.exists():
        with st.expander("📊 Public-Gathering Venue Reference Dataset (6 Archetypes — Zero PII)", expanded=False):
            st.dataframe(pd.read_csv(VENUE_SCENARIOS_CSV), width="stretch", hide_index=True)


def _render_recognition_history(db: CrowdDatabase) -> None:
    st.markdown("#### E. Recognition History Audit Log")
    cam_choices = ["ALL"] + db.get_recognition_cameras()

    hc1, hc2, hc3 = st.columns(3)
    f_status = hc1.selectbox("Recognition Status", ["ALL", "RECOGNIZED", "UNKNOWN"], key="id_hist_status")
    f_cam = hc2.selectbox("Camera / Source ID", cam_choices, key="id_hist_cam")
    f_lim = hc3.selectbox("Max Rows", [50, 120, 250], index=1, key="id_hist_lim")

    df = db.get_recognition_logs(status=f_status, camera_id=f_cam, limit=int(f_lim))
    if df.empty:
        st.info("No recognition logs match the selected filters.")
        return

    disp = df.copy()
    disp["person_id"] = disp["person_id"].fillna("—")
    disp["confidence"] = (disp["confidence"].astype(float) * 100.0).round(1).astype(str) + "%"
    disp["source_type"] = disp["is_demo"].apply(lambda v: "DEMO" if int(v) == 1 else "LIVE")
    st.dataframe(
        disp[["ts_iso", "person_id", "recognized_name", "status", "confidence", "camera_id", "track_id", "source_type"]],
        width="stretch",
        hide_index=True,
    )
    st.download_button(
        "⬇️ Download Recognition History (CSV)",
        data=disp.to_csv(index=False).encode("utf-8"),
        file_name="crowdpulse_recognition_history.csv",
        mime="text/csv",
    )


def render_identity_management_tab(db: CrowdDatabase, id_mgr: IdentityManager, last_res: Any = None) -> None:
    """Render the complete 5-page Face Recognition & Individual Identity Management section."""
    st.subheader("Face Recognition & Individual Identity Management")
    role, perms = _render_auth_bar(db, id_mgr)

    sub_a, sub_b, sub_c, sub_d, sub_e = st.tabs(
        [
            "A. Live Face Recognition",
            "B. Registered Individuals",
            "C. Individual Search",
            "D. Recognition Analytics",
            "E. Recognition History",
        ]
    )
    with sub_a:
        _render_live_recognition(db, id_mgr, last_res, role, perms)
    with sub_b:
        _render_registered_individuals(db, id_mgr, role, perms)
    with sub_c:
        _render_individual_search(db, id_mgr, role, perms)
    with sub_d:
        _render_recognition_analytics(db)
    with sub_e:
        _render_recognition_history(db)
