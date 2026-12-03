"""
JIVA Intelligent Agent UI Page.
Streamlit interface for autonomous multimodal health-screening orchestration.
Provides strict separation between Patient Evaluation Mode and Demonstration & Benchmark Mode,
input validation, Laya typed decision review, fault-tolerant execution, and multi-format report downloads.
"""

from pathlib import Path
import streamlit as st

from agent import (
    JivaAgent,
    ModuleStatus,
    LayaDecisionEngine,
    default_laya_engine,
    IntelligentRouter
)


@st.cache_resource
def get_cached_laya_engine() -> LayaDecisionEngine:
    """
    Caches the Laya Decision Engine across Streamlit reruns.
    Prevents repeated expensive model initializations and maintains session performance.
    """
    return default_laya_engine


def render_agent_page():
    """Renders the JIVA Intelligent Agent orchestration workflow."""

    st.markdown(
        """
        <div style="margin-bottom: 1.5rem;">
            <h2 style="font-size: 2.2rem; font-weight: 800; color: #252525; margin-bottom: 0.4rem; letter-spacing: -0.03em;">
                JIVA Intelligent Agent
            </h2>
            <p style="color: #707070; font-size: 1.05rem; margin: 0;">
                Autonomous multimodal health-screening coordinator powered by Laya typed decision engine.
                Ingests breath VOCs, cardiopulmonary audio, chest radiographs, and facial video rPPG.
            </p>
        </div>
        """,
        unsafe_allow_html=True
    )

    laya_engine = get_cached_laya_engine()
    agent = JivaAgent(router=IntelligentRouter(laya_engine=laya_engine))

    # Session State Initialization
    if "evaluation_mode" not in st.session_state:
        st.session_state["evaluation_mode"] = "USER"
    if "demo_inputs" not in st.session_state:
        st.session_state["demo_inputs"] = []
    if "agent_inputs" not in st.session_state:
        st.session_state["agent_inputs"] = []
    if "agent_result" not in st.session_state:
        st.session_state["agent_result"] = None
    if "user_prompt" not in st.session_state:
        st.session_state["user_prompt"] = ""

    # Top Control Bar: Mode Selection and Session Reset
    col_mode, col_reset = st.columns([3, 1])

    with col_mode:
        mode_label = st.radio(
            "Select Evaluation Mode:",
            [
                "Patient Evaluation Mode (Upload Clinical Data)",
                "Demonstration & Benchmark Mode (Preset Assets)"
            ],
            index=0 if st.session_state["evaluation_mode"] == "USER" else 1,
            horizontal=True,
            key="radio_eval_mode"
        )
        selected_mode = "USER" if "Patient Evaluation" in mode_label else "DEMO"

        # Mode transition: purge stale state immediately
        if selected_mode != st.session_state["evaluation_mode"]:
            st.session_state["evaluation_mode"] = selected_mode
            st.session_state["agent_inputs"] = []
            st.session_state["demo_inputs"] = []
            st.session_state["agent_result"] = None
            st.session_state["user_prompt"] = ""
            st.rerun()

    with col_reset:
        st.markdown("<div style='height: 28px;'></div>", unsafe_allow_html=True)
        if st.button("🔄 Reset / Clear Session", use_container_width=True, key="btn_reset_session"):
            st.session_state["agent_inputs"] = []
            st.session_state["demo_inputs"] = []
            st.session_state["agent_result"] = None
            st.session_state["user_prompt"] = ""
            st.rerun()

    st.markdown("<br>", unsafe_allow_html=True)

    # =========================================================================
    # MODE 1: DEMONSTRATION & BENCHMARK MODE
    # =========================================================================
    if st.session_state["evaluation_mode"] == "DEMO":
        st.markdown(
            """
            <div style="background:#FFFBEB; border:1px solid #FCD34D; border-left:5px solid #F59E0B; padding:16px 20px; border-radius:12px; margin-bottom:1.5rem;">
                <span style="color:#B45309; font-weight:800; font-size:1.05rem;">🔬 DEMONSTRATION & BENCHMARK MODE ACTIVE</span>
                <p style="color:#92400E; font-size:0.92rem; margin:6px 0 0 0; line-height:1.5;">
                    This mode evaluates pre-configured research demonstration assets for algorithm validation.
                    Findings represent simulated/sample benchmark inputs and <b>MUST NOT be interpreted as actual patient clinical findings</b>.
                </p>
            </div>
            """,
            unsafe_allow_html=True
        )

        st.markdown("##### Quick Evaluation Presets")
        col_p1, col_p2, col_p3 = st.columns(3)

        if col_p1.button("Load All 4 Modalities (Full Benchmark)", use_container_width=True, key="btn_load_full"):
            st.session_state["demo_inputs"] = [
                "data/lung_cancer.csv",
                "audio_cough.wav",
                "sample_x_ray.jpeg",
                "scratch/test_face_video.mp4"
            ]
            st.session_state["agent_result"] = None
            st.session_state["user_prompt"] = "Comprehensive multimodal health-risk screening across all modalities"
            st.rerun()

        if col_p2.button("Load VOC + Cardiopulmonary Audio", use_container_width=True, key="btn_load_voc_audio"):
            st.session_state["demo_inputs"] = [
                "data/lung_cancer.csv",
                "audio_cough.wav"
            ]
            st.session_state["agent_result"] = None
            st.session_state["user_prompt"] = "Analyze breath VOC biomarkers and lung cough sounds"
            st.rerun()

        if col_p3.button("Load Chest X-ray + Video rPPG", use_container_width=True, key="btn_load_xray_vid"):
            st.session_state["demo_inputs"] = [
                "sample_x_ray.jpeg",
                "scratch/test_face_video.mp4"
            ]
            st.session_state["agent_result"] = None
            st.session_state["user_prompt"] = "Screen thoracic X-ray and extract physiological heart rate via video rPPG"
            st.rerun()

        if not st.session_state["demo_inputs"]:
            st.info("Please select one of the Quick Evaluation Presets above to load demonstration assets.")
            return

        active_inputs = list(st.session_state["demo_inputs"])

        # Display Loaded Demonstration Assets Inventory
        st.markdown("##### Demonstration Assets Loaded for Benchmark")
        demo_cols = st.columns(len(active_inputs))
        modality_labels = {
            "csv": ("VOC Biomarkers", "Research Breath Dataset"),
            "wav": ("Cardiopulmonary Audio", "Acoustic auscultation recording"),
            "jpeg": ("Chest Radiograph", "Anonymized thoracic radiograph"),
            "mp4": ("Facial Video rPPG", "Synthetic pulse video clip")
        }
        for idx, item in enumerate(active_inputs):
            p = Path(item)
            ext = p.suffix.lower().replace(".", "")
            mod_title, mod_desc = modality_labels.get(ext, ("Multimodal Asset", "Demo file"))
            with demo_cols[idx]:
                st.markdown(
                    f"""
                    <div style="background:#FFFFFF; border:1px solid #E5E7EB; border-radius:10px; padding:12px; margin-bottom:12px;">
                        <span style="background:#FEF3C7; color:#92400E; font-weight:700; font-size:0.75rem; padding:2px 8px; border-radius:6px;">
                            DEMO ASSET
                        </span>
                        <div style="font-weight:700; font-size:0.9rem; color:#1F2937; margin-top:6px;">{p.name}</div>
                        <div style="font-size:0.8rem; color:#4B63E6; font-weight:600;">{mod_title}</div>
                        <div style="font-size:0.75rem; color:#6B7280;">{mod_desc}</div>
                    </div>
                    """,
                    unsafe_allow_html=True
                )

        user_request_val = st.session_state.get("user_prompt", "")

    # =========================================================================
    # MODE 2: USER CLINICAL EVALUATION MODE
    # =========================================================================
    else:
        st.markdown(
            """
            <div style="background:#ECFDF5; border:1px solid #A7F3D0; border-left:5px solid #10B981; padding:16px 20px; border-radius:12px; margin-bottom:1.5rem;">
                <span style="color:#065F46; font-weight:800; font-size:1.05rem;">👤 PATIENT EVALUATION MODE ACTIVE</span>
                <p style="color:#047857; font-size:0.92rem; margin:6px 0 0 0; line-height:1.5;">
                    Runs exclusively on files explicitly uploaded in the current session.
                    <b>Demonstration benchmark files are strictly excluded</b>, and missing modalities will be identified.
                </p>
            </div>
            """,
            unsafe_allow_html=True
        )

        user_request_val = st.text_input(
            "Clinical Request / Screening Directive (Optional):",
            value=st.session_state.get("user_prompt", ""),
            placeholder="e.g., 'Screen for respiratory abnormalities and physiological vital signs' (leave blank for automatic full evaluation)",
            help="Laya evaluates this prompt alongside validated inputs to make typed execution decisions."
        )

        uploaded_files = st.file_uploader(
            "Upload patient screening files (VOC CSV, Audio WAV/MP3, X-ray PNG/JPG, Video MP4/AVI):",
            type=["csv", "wav", "mp3", "m4a", "png", "jpg", "jpeg", "mp4", "avi", "mov", "webm"],
            accept_multiple_files=True,
            key="agent_multi_uploader"
        )

        # STRICT SEPARATION: User mode never falls back to demo assets
        active_inputs = list(uploaded_files) if uploaded_files else []

        if not active_inputs:
            st.info("Please upload one or more patient files above to begin evaluation.")
            with st.container(key="agent-intake-status"):
                st.markdown("##### Modality Intake Status")
                col_m1, col_m2, col_m3, col_m4 = st.columns(4)
                col_m1.warning("VOC Biomarkers: ❌ Missing")
                col_m2.warning("Cardiopulmonary Audio: ❌ Missing")
                col_m3.warning("Chest Radiograph: ❌ Missing")
                col_m4.warning("Facial Video rPPG: ❌ Missing")
            return

    # =========================================================================
    # SHARED PIPELINE: INPUT IDENTIFICATION, ROUTING, & EXECUTION GATING
    # =========================================================================

    st.markdown("<br><hr style='border-color: #e8e8e8; margin-bottom: 1.5rem;'><br>", unsafe_allow_html=True)
    st.markdown("### 2. Input Identification & Modality Validation")

    analyzed_inputs = agent.analyze_inputs(active_inputs)

    # Modality coverage checklist
    present_modalities = {inp.modality.value for inp in analyzed_inputs if inp.is_valid}
    all_modalities = {"voc": "VOC Biomarkers", "audio": "Cardiopulmonary Audio", "xray": "Chest Radiograph", "video": "Facial Video rPPG"}

    with st.container(key="agent-coverage-status"):
        st.markdown("##### Modality Coverage Checklist")
        chk_cols = st.columns(4)
        for idx, (m_key, m_name) in enumerate(all_modalities.items()):
            with chk_cols[idx]:
                if m_key in present_modalities:
                    st.success(f"{m_name}: ✅ Detected")
                else:
                    st.warning(f"{m_name}: ⚠️ Missing")

    st.markdown("<br>", unsafe_allow_html=True)

    cols = st.columns(len(analyzed_inputs) if len(analyzed_inputs) <= 4 else 4)
    for idx, inp in enumerate(analyzed_inputs):
        col = cols[idx % 4]
        status_color = "#10B981" if inp.is_valid else "#EF4444"
        badge_bg = "#ECFDF5" if inp.is_valid else "#FEF2F2"
        badge_border = "#A7F3D0" if inp.is_valid else "#FCA5A5"

        with col:
            st.markdown(
                f"""
                <div style="background:#FFFFFF; border:1px solid #E5E7EB; border-radius:14px; padding:16px; margin-bottom:12px;">
                    <div style="display:flex; justify-content:space-between; align-items:center; margin-bottom:8px;">
                        <span style="font-weight:700; font-size:0.85rem; color:#4B63E6; text-transform:uppercase;">
                            {inp.modality.value}
                        </span>
                        <span style="background:{badge_bg}; color:{status_color}; border:1px solid {badge_border}; font-weight:700; font-size:0.75rem; padding:2px 8px; border-radius:6px;">
                            {'VALID' if inp.is_valid else 'INVALID'}
                        </span>
                    </div>
                    <div style="font-weight:700; font-size:0.95rem; color:#1F2937; word-break:break-all; margin-bottom:6px;">
                        {Path(inp.source_name).name}
                    </div>
                    <div style="font-size:0.82rem; color:#6B7280; line-height:1.4;">
                        {inp.validation_message}
                    </div>
                </div>
                """,
                unsafe_allow_html=True
            )

    # 3. Execution Plan Review with Laya Decisions
    st.markdown("<br>", unsafe_allow_html=True)
    st.markdown("### 3. Laya Intelligent Routing & Plan Review")

    plan = agent.create_execution_plan(analyzed_inputs, user_request=user_request_val)

    if not plan.selected_modules:
        st.warning("No executable modules could be scheduled based on the provided inputs and clinical request.")
        if plan.warnings:
            for w in plan.warnings:
                st.caption(f"⚠️ {w}")
        return

    # Laya Decision Engine Banner
    engine_badge = "Laya System 1 Decision Engine" if plan.routing_engine == "laya" else "Deterministic Fallback Router"
    engine_color = "#4B63E6" if plan.routing_engine == "laya" else "#6B7280"

    st.markdown(
        f"""
        <div style="background:#EDF1FF; border:1px solid #C7D2FE; border-left:4px solid {engine_color}; padding:16px 20px; border-radius:12px; margin-bottom:1.5rem;">
            <div style="display:flex; justify-content:space-between; align-items:center; margin-bottom:8px;">
                <span style="color:#1E3A8A; font-weight:800; font-size:1.0rem;">
                    Execution Plan ({plan.plan_id})
                </span>
                <span style="background:#FFFFFF; color:{engine_color}; border:1px solid #C7D2FE; font-weight:700; font-size:0.75rem; padding:3px 10px; border-radius:20px;">
                    {engine_badge}
                </span>
            </div>
            <div style="color:#2563EB; font-size:0.92rem; margin-bottom:6px;">
                Scheduled Modules: <b>{' &bull; '.join([m.upper() for m in plan.selected_modules])}</b>
            </div>
            <div style="color:#4B5563; font-size:0.82rem;">
                Enforced Constraint: Final Plan = (Laya Selection) &cap; (Supported Modules) &cap; (Valid Inputs)
            </div>
        </div>
        """,
        unsafe_allow_html=True
    )

    # Display Laya Decision Breakdown
    if plan.laya_decisions:
        st.markdown("##### Laya Typed Decisions & Routing Confidence")
        st.caption("ℹ️ *Routing confidence reflects decision-engine dispatch certainty, not clinical diagnostic probability or disease risk.*")
        laya_cols = st.columns(4)
        field_labels = {
            "run_voc": "VOC Biomarkers",
            "run_video": "Facial Video rPPG",
            "run_audio": "Cardiopulmonary Audio (Acoustic Heuristics)",
            "run_xray": "Chest Radiograph"
        }
        for idx, (f_name, label) in enumerate(field_labels.items()):
            col = laya_cols[idx]
            dec_val = plan.laya_decisions.get("field_decisions", {}).get(f_name)
            conf_val = plan.laya_decisions.get("confidence_scores", {}).get(f_name, 0.0)
            status_text = "SCHEDULED" if dec_val else "SKIPPED"
            badge_color = "#10B981" if dec_val else "#9CA3AF"

            with col:
                st.markdown(
                    f"""
                    <div style="background:#FFFFFF; border:1px solid #E5E7EB; border-radius:10px; padding:12px; text-align:center;">
                        <div style="font-size:0.78rem; font-weight:700; color:#6B7280; margin-bottom:4px;">{label}</div>
                        <div style="font-size:0.95rem; font-weight:800; color:{badge_color}; margin-bottom:4px;">{status_text}</div>
                        <div style="font-size:0.75rem; color:#4B5563;">Routing Conf: {conf_val * 100:.1f}%</div>
                    </div>
                    """,
                    unsafe_allow_html=True
                )

    # Review Advisory Alert if flagged
    if plan.needs_review:
        st.warning(
            f"⚠️ **Clinical Review Advisory**: Laya flagged decisions requiring human-in-the-loop validation: "
            f"{'; '.join(plan.review_reasons)}"
        )

    # Warnings / Rejections
    if plan.warnings:
        with st.expander("Inspection Warnings & Validation Gates", expanded=False):
            for w in plan.warnings:
                st.markdown(f"• {w}")

    # Execution Action Button
    col_exec, _ = st.columns([1, 2])
    with col_exec:
        btn_label = (
            "🚀 Run Demonstration Benchmark Evaluation"
            if st.session_state["evaluation_mode"] == "DEMO"
            else "🚀 Execute Patient Screening Pipeline"
        )
        if st.button(btn_label, type="primary", use_container_width=True, key="btn_exec_pipeline"):
            progress_bar = st.progress(0)
            status_text = st.empty()

            def progress_cb(pct, msg):
                progress_bar.progress(pct)
                status_text.text(msg)

            eval_mode = st.session_state["evaluation_mode"]
            result = agent.execute_plan(
                plan=plan,
                validated_inputs=analyzed_inputs,
                progress_callback=progress_cb,
                evaluation_mode=eval_mode
            )

            st.session_state["agent_result"] = result
            progress_bar.empty()
            status_text.empty()
            st.rerun()

    # =========================================================================
    # 4. CONSOLIDATED SCREENING FINDINGS & PROVENANCE AUDIT
    # =========================================================================
    if st.session_state.get("agent_result"):
        res = st.session_state["agent_result"]

        st.markdown("<br><hr style='border-color: #e8e8e8; margin-bottom: 2rem;'><br>", unsafe_allow_html=True)
        st.markdown("### 4. Consolidated Screening Findings")

        # Provenance Banner & Audit Box
        is_demo_result = getattr(res, "evaluation_mode", "USER") == "DEMO"
        if is_demo_result:
            st.markdown(
                """
                <div style="background:#FEF3C7; border:1px solid #F59E0B; border-left:5px solid #D97706; padding:16px 20px; border-radius:12px; margin-bottom:1.5rem;">
                    <span style="color:#92400E; font-weight:800; font-size:1.05rem;">
                        ⚠️ DEMONSTRATION BENCHMARK EVALUATION ONLY — RESEARCH DEMO DATA
                    </span>
                    <p style="color:#B45309; font-size:0.92rem; margin:6px 0 0 0; line-height:1.5;">
                        This report was generated using pre-configured benchmark demonstration assets.
                        Findings represent experimental sample inputs and <b>MUST NOT be interpreted as actual patient clinical findings</b>.
                    </p>
                </div>
                """,
                unsafe_allow_html=True
            )
        else:
            st.markdown(
                """
                <div style="background:#ECFDF5; border:1px solid #10B981; border-left:5px solid #059669; padding:16px 20px; border-radius:12px; margin-bottom:1.5rem;">
                    <span style="color:#065F46; font-weight:800; font-size:1.05rem;">
                        👤 CLINICAL USER EVALUATION — PATIENT DATA
                    </span>
                    <p style="color:#047857; font-size:0.92rem; margin:6px 0 0 0; line-height:1.5;">
                        Evaluated from files explicitly uploaded during the current user session.
                    </p>
                </div>
                """,
                unsafe_allow_html=True
            )

        # Provenance Inventory Summary
        with st.container(key="agent-provenance-audit"):
            with st.expander("🔍 Provenance & Modality Execution Audit", expanded=True):
                st.markdown(
                    f"""
                    - **Evaluation Mode:** `{'DEMONSTRATION (Benchmark Assets)' if is_demo_result else 'USER EVALUATION (Patient Data)'}`
                    - **Data Source:** {getattr(res, 'data_source_type', 'Patient Files')}
                    - **Session ID:** `{res.session_id}`
                    - **Execution Timestamp:** `{res.timestamp}`
                    - **Requested Modalities:** `[{', '.join(res.execution_plan).upper()}]`
                    - **Successfully Executed:** `[{', '.join(res.successful_modules).upper()}]`
                    - **Incomplete / Skipped:** `[{', '.join(res.failed_modules + res.skipped_modules + res.unavailable_modules).upper() or 'None'}]`
                    """
                )
                files_eval = getattr(res, "files_evaluated", [])
                if files_eval:
                    st.markdown("**Evaluated Files Inventory:**")
                    for f in files_eval:
                        st.caption(f"📄 **{f.get('filename')}** ({f.get('modality').upper()}) — Status: `{f.get('status').upper()}` [{f.get('source_type')}]")

        # Executive Summary Box
        st.markdown(
            f"""
            <div style="background:#FFFFFF; border:1px solid #E5E7EB; border-radius:16px; padding:22px; margin-bottom:20px; box-shadow:0 4px 12px rgba(0,0,0,0.03);">
                <div style="color:#4B63E6; font-size:0.85rem; font-weight:800; text-transform:uppercase; letter-spacing:0.05em; margin-bottom:8px;">
                    Executive Analysis Summary
                </div>
                <div style="color:#1F2937; font-size:0.98rem; line-height:1.65; white-space:pre-line; margin-bottom:16px;">
                    {res.overall_summary}
                </div>
                <div style="background:#EDF1FF; border-left:4px solid #4B63E6; padding:12px 16px; border-radius:8px;">
                    <div style="color:#1E3A8A; font-weight:700; font-size:0.92rem; margin-bottom:2px;">Clinical Screening Impression:</div>
                    <div style="color:#1E3A8A; font-size:0.92rem;">{res.clinical_impression}</div>
                </div>
            </div>
            """,
            unsafe_allow_html=True
        )

        # Cross-modality findings
        if res.cross_modal_correlations or res.discrepancies:
            st.markdown("#### Multimodal Synergies & Observations")
            c1, c2 = st.columns(2)
            with c1:
                if res.cross_modal_correlations:
                    st.markdown("##### Congruent Correlations")
                    for c in res.cross_modal_correlations:
                        st.info(c)
            with c2:
                if res.discrepancies:
                    st.markdown("##### Modal Discrepancies")
                    for d in res.discrepancies:
                        st.warning(d)

        # Individual Module Findings
        st.markdown("#### Individual Modality Results")
        mod_cols = st.columns(len(res.module_results))
        for idx, (m_name, m_out) in enumerate(res.module_results.items()):
            col = mod_cols[idx]
            with col:
                st.markdown(f"##### {m_name.upper()} Analysis")
                if m_out.status == ModuleStatus.SUCCESS:
                    d = m_out.data
                    if m_name == "voc":
                        cls_name = d.get("predicted_class", "N/A")
                        conf = d.get("confidence_pct", 0)
                        badge_class = "risk-badge-cancer" if cls_name == "Cancer" else ("risk-badge-benign" if cls_name == "Benign" else "risk-badge-control")
                        st.markdown(f'<div class="{badge_class}">Class: {cls_name} ({conf:.1f}%)</div>', unsafe_allow_html=True)
                    elif m_name == "audio":
                        sound = d.get("sound_type", "N/A")
                        conf = d.get("confidence_pct", 0)
                        st.markdown(
                            f'<div class="metric-card"><div class="metric-label">{sound}</div>'
                            f'<div class="metric-value">{conf:.1f}% (Acoustic Heuristic)</div>'
                            f'<div style="font-size:0.72rem; color:#6B7280; margin-top:4px;">Experimental signal metric; not clinical probability.</div></div>',
                            unsafe_allow_html=True
                        )
                    elif m_name == "xray":
                        finding = d.get("primary_finding", "N/A")
                        risk = d.get("risk_assessment", "N/A")
                        st.markdown(f'<div class="metric-card"><div class="metric-label">{risk}</div><div class="metric-value">{finding[:20]}...</div></div>', unsafe_allow_html=True)
                    elif m_name == "video":
                        hr = d.get("heart_rate", 0)
                        unit = d.get("unit", "BPM")
                        quality = d.get("signal_quality", "N/A")
                        st.markdown(f'<div class="metric-card"><div class="metric-label">Signal: {quality}</div><div class="metric-value">{hr:.1f} {unit}</div></div>', unsafe_allow_html=True)
                else:
                    st.error(f"Status: {m_out.status.value.upper()}\n{m_out.error}")

        # Recommended Follow-up Actions
        if res.recommended_actions:
            st.markdown("<br>", unsafe_allow_html=True)
            st.markdown("#### Recommended Follow-up Actions")
            for act in res.recommended_actions:
                st.markdown(f"• **{act}**")

        # 5. Consolidated Multi-Format Report Downloads
        st.markdown("<br><hr style='border-color: #e8e8e8; margin-bottom: 1.5rem;'><br>", unsafe_allow_html=True)
        st.markdown("### 5. Download Consolidated Screening Report")

        mode_file_prefix = "DEMO" if is_demo_result else "CLINICAL"
        dl_col1, dl_col2, dl_col3, dl_col4 = st.columns(4)

        with dl_col1:
            pdf_bytes = agent.export_report(res, format="pdf")
            st.download_button(
                label="📄 Download PDF",
                data=pdf_bytes,
                file_name=f"JIVA_{mode_file_prefix}_Report_{res.session_id}.pdf",
                mime="application/pdf",
                use_container_width=True,
                key="btn_dl_pdf_agent"
            )

        with dl_col2:
            docx_bytes = agent.export_report(res, format="docx")
            st.download_button(
                label="📝 Download DOCX",
                data=docx_bytes,
                file_name=f"JIVA_{mode_file_prefix}_Report_{res.session_id}.docx",
                mime="application/vnd.openxmlformats-officedocument.wordprocessingml.document",
                use_container_width=True,
                key="btn_dl_docx_agent"
            )

        with dl_col3:
            html_str = agent.export_report(res, format="html")
            st.download_button(
                label="🌐 Download HTML",
                data=html_str,
                file_name=f"JIVA_{mode_file_prefix}_Report_{res.session_id}.html",
                mime="text/html",
                use_container_width=True,
                key="btn_dl_html_agent"
            )

        with dl_col4:
            json_str = agent.export_report(res, format="json")
            st.download_button(
                label="💾 Download JSON",
                data=json_str,
                file_name=f"JIVA_{mode_file_prefix}_Data_{res.session_id}.json",
                mime="application/json",
                use_container_width=True,
                key="btn_dl_json_agent"
            )

        # Healthcare Disclaimer
        st.markdown(
            f"""
            <div class="disclaimer-box">
                <b>Healthcare Disclaimer:</b> {res.disclaimer}
            </div>
            """,
            unsafe_allow_html=True
        )
