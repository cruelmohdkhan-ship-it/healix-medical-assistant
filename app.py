# app.py — HEALIX Final
import streamlit as st
import json
import os
from med_algo import run_analysis, run_chat, generate_ics_file

# --- PAGE SETUP ---
st.set_page_config(page_title="HEALIX | AI Medical Assistant", page_icon="🩺", layout="wide", initial_sidebar_state="expanded")

# --- STYLING ---
st.markdown("""
<style>
    .stApp { background-color: #0e1117; color: white; }
    .med-card { background: #1e293b; border-radius: 10px; padding: 15px; margin-bottom: 10px; border-left: 5px solid #3b82f6; }
    .med-name { font-size: 1.1rem; font-weight: bold; color: #60a5fa; }
    .diet-pill { display: inline-block; background: #064e3b; padding: 5px 10px; border-radius: 15px; margin: 3px; font-size: 0.85rem; }
    .allergy-box { background: #450a0a; color: #fca5a5; padding: 10px; border-radius: 5px; border: 1px solid #7f1d1d; }
    .side-cal-item { background: #0f172a; padding: 10px; border-radius: 8px; margin-bottom: 8px; border: 1px solid #334155; }
    .time-tag { color: #f59e0b; font-weight: bold; font-size: 0.8rem; }
</style>
""", unsafe_allow_html=True)

# --- STATE ---
if 'auth' not in st.session_state: st.session_state.auth = False
if 'data' not in st.session_state: st.session_state.data = None
if 'chat_history' not in st.session_state: st.session_state.chat_history = []

# --- LOGIN ---
if not st.session_state.auth:
    st.markdown("<br><br><h1 style='text-align:center'>🩺 HEALIX</h1>", unsafe_allow_html=True)
    c1,c2,c3 = st.columns([1,2,1])
    with c2:
        with st.form("login"):
            u = st.text_input("Username")
            p = st.text_input("Password", type="password")
            if st.form_submit_button("Secure Login"):
                if u=="admin" and p=="123":
                    st.session_state.auth = True
                    st.rerun()
                else:
                    st.error("Access Denied")
    st.stop()

# --- SIDEBAR ---
with st.sidebar:
    st.header("HEALIX AI")
    st.markdown("Analysis Mode")
    mode = st.radio("", ["Pharmacist", "Radiologist"], label_visibility="collapsed")

    st.markdown("### 👨‍👩‍👧‍👦 Family Hub")
    st.selectbox("Select Profile", ["Syed (Self)", "Aisha (Child)", "Parent"])

    st.markdown("---")
    # Settings (Developer tools are protected to avoid accidental toggles during demos)
    turbo_mode = False
    debug_mode = False

    with st.expander("⚙️ Settings"):
        st.caption("General settings")
        st.session_state.setdefault("_dev_unlocked", False)

        dev_key = st.text_input("Developer unlock", type="password", help="For internal testing only.")

        expected = os.environ.get("HEALIX_DEV_KEY", "")
        if expected and dev_key == expected:
            st.session_state._dev_unlocked = True
        elif (not expected) and dev_key == "healix-dev":
            # fallback unlock for local dev; set HEALIX_DEV_KEY in production
            st.session_state._dev_unlocked = True

        if st.session_state._dev_unlocked:
            st.markdown("**Developer tools**")
            turbo_mode = st.checkbox("Internal testing: skip analysis (uses preset output)", value=False)
            debug_mode = st.checkbox("Debug mode (show OCR / model details)", value=False)
        else:
            st.caption("(Developer tools locked)")

    st.markdown("---")
    st.markdown("### 📅 Dose Schedule")
    if st.session_state.data and st.session_state.data.get('medicines'):
        for med in st.session_state.data.get('medicines', []):
            st.markdown(f"""
            <div class='side-cal-item'>
                <span class='time-tag'>🕒 {med.get('timing', 'Daily')}</span><br>
                <b>{med.get('name')}</b><br>
                <small>{med.get('dosage')}</small>
            </div>""", unsafe_allow_html=True)
    else:
        st.caption("Scan a prescription to see your schedule.")

    st.markdown("---")
    if st.button("🔄 Clear & New Submission", use_container_width=True):
        st.session_state.data = None
        st.session_state.chat_history = []
        st.rerun()
    st.caption("System: Hybrid OCR + Local Models Active")

# --- MAIN PAGE ---
c_left, c_right = st.columns([1, 1.3], gap="large")

with c_left:
    st.subheader("Document Upload")
    uploaded = st.file_uploader("Upload Image", type=['jpg','png','jpeg'])
    if uploaded:
        st.image(uploaded, caption="Document Preview", use_container_width=True)
        if st.button("🚀 Analyze Now", type="primary", use_container_width=True):
            with st.spinner("HEALIX is analyzing..."):
                data, err = run_analysis(
                    uploaded.getvalue(),
                    mode,
                    turbo_mode=turbo_mode,
                    debug_mode=debug_mode,
                )
                if err:
                    st.error(err)
                    st.caption("Tips: use good lighting, keep the paper flat, and avoid blur/glare.")
                else:
                    st.session_state.data = data
                    q = data.get('follow_up_question', "How can I help you?")
                    st.session_state.chat_history = [{'role': 'assistant', 'content': q}]
                    st.rerun()

with c_right:
    st.subheader("Intelligence Dashboard")
    data = st.session_state.data
    if data:
        st.success(f"**Diagnosis:** {data.get('diagnosis', 'Complete')}")
        if debug_mode and data.get('_debug'):
            with st.expander("Debug details"):
                st.json(data.get('_debug', {}))

        st.markdown("---")

        if data.get('type') == 'prescription':
            st.caption("MEDICINES")
            for med in data.get('medicines', []):
                st.markdown(f"""
                <div class="med-card">
                    <div class="med-name">{med.get('name')} <span style="font-size:0.8rem; float:right;">{med.get('dosage')}</span></div>
                    <div><b>Purpose:</b> {med.get('purpose')}</div>
                    <div><b>Timing:</b> {med.get('timing')}</div>
                    <div><b>Duration:</b> {med.get('duration')}</div>
                </div>""", unsafe_allow_html=True)
            ics = generate_ics_file(data.get('medicines', []))
            st.download_button("➕ Add to Calendar", ics, "meds.ics", "text/calendar")

        elif data.get('type') == 'xray':
            st.caption("FINDINGS")
            for find in data.get('findings', []):
                st.info(f"📍 {find}")
            st.caption("RECOMMENDATIONS")
            for rec in data.get('recommendations', []):
                st.warning(rec)

        st.markdown("---")
        c1, c2 = st.columns(2)
        with c1:
            st.caption("DIET")
            for tip in data.get('dietary_advice', []):
                st.markdown(f"<span class='diet-pill'>🥗 {tip}</span>", unsafe_allow_html=True)
        with c2:
            st.caption("ALERTS")
            st.markdown(f"<div class='allergy-box'>⚠️ {data.get('allergy_warnings', 'None')}</div>", unsafe_allow_html=True)
    else:
        st.info("Upload a document to begin.")

# --- CHAT ---
st.markdown("---")
st.subheader("💬 Dr. HEALIX | Virtual Nurse Assistant")
for msg in st.session_state.chat_history:
    st.chat_message(msg['role']).write(msg['content'])

if prompt := st.chat_input("Ask a question..."):
    st.session_state.chat_history.append({'role': 'user', 'content': prompt})
    st.chat_message("user").write(prompt)
    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):
            ctx = st.session_state.data if st.session_state.data else {}
            reply = run_chat(st.session_state.chat_history, prompt, ctx)
            st.write(reply)
            st.session_state.chat_history.append({'role': 'assistant', 'content': reply})
