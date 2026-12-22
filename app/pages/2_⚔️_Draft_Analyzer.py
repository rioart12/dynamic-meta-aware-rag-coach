import sys
from pathlib import Path

# Enforce project root in sys.path
ROOT_DIR = Path(__file__).resolve().parent.parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

"""Page 2: Interactive Draft Board & Win Rate Prediction Engine
=============================================================
Enables 5v5 competitive draft simulation, game-rule validation,
XGBoost win probability inference, and feature contribution breakdown.
"""

import streamlit as st
import pandas as pd
from app.config import PATCH_ORDER, DEFAULT_PATCH
from app.data.loader import get_hero_names, load_hero_metadata
from app.models.xgboost_model import predict_draft_win_rate, load_xgboost_model
from app.utils.validation import validate_draft

st.set_page_config(page_title="Draft Analyzer | MLBB AI Coach", page_icon="⚔️", layout="wide")

st.title("⚔️ Interactive Draft Board & Win Prediction")
st.caption("Machine Learning Draft Analytics · XGBoost Classifier (SET B - 20 Features)")

hero_list = get_hero_names()
df_heroes = load_hero_metadata().set_index("hero_name")

# Quick Preset Draf Turnamen
with st.expander("⚡ Muat Contoh Draf Turnamen Nyata (M5 / MPL S14)", expanded=False):
    pcol1, pcol2 = st.columns(2)
    with pcol1:
        if st.button("🏆 Muat Draf M5 Grand Final (Devu vs Geek Fam ID)"):
            st.session_state["b1"] = "Terizla"
            st.session_state["b2"] = "Baxia"
            st.session_state["b3"] = "Valentina"
            st.session_state["b4"] = "Ixia"
            st.session_state["b5"] = "Diggie"
            st.session_state["r1"] = "Dyrroth"
            st.session_state["r2"] = "Hayabusa"
            st.session_state["r3"] = "Kadita"
            st.session_state["r4"] = "Bruno"
            st.session_state["r5"] = "Kaja"
            st.session_state["bans"] = ["Joy", "Wanwan", "Angela", "Nolan", "Faramis"]
            st.rerun()

    with pcol2:
        if st.button("🏆 Muat Draf MPL ID S14 Final (Liquid ID vs RRQ)"):
            st.session_state["b1"] = "Barats"
            st.session_state["b2"] = "Alpha"
            st.session_state["b3"] = "Faramis"
            st.session_state["b4"] = "Ixia"
            st.session_state["b5"] = "Mathilda"
            st.session_state["r1"] = "Terizla"
            st.session_state["r2"] = "Ling"
            st.session_state["r3"] = "Angela"
            st.session_state["r4"] = "Harith"
            st.session_state["r5"] = "Chou"
            st.session_state["bans"] = ["Chip", "Suyou", "Zhuxin", "Fanny", "Hilda"]
            st.rerun()

# Target Patch Selector for Draft Analysis
c_patch, _ = st.columns([2, 4])
with c_patch:
    target_patch = st.selectbox("Versi Patch Turnamen:", PATCH_ORDER, index=PATCH_ORDER.index(DEFAULT_PATCH))

st.markdown("---")

# Draft Selection Board
col_blue, col_red = st.columns(2)

with col_blue:
    st.markdown("### 🔵 BLUE TEAM PICKS")
    b1 = st.selectbox("Pick 1 (Blue)", hero_list, index=hero_list.index(st.session_state.get("b1", "Terizla")), key="sel_b1")
    b2 = st.selectbox("Pick 2 (Blue)", hero_list, index=hero_list.index(st.session_state.get("b2", "Baxia")), key="sel_b2")
    b3 = st.selectbox("Pick 3 (Blue)", hero_list, index=hero_list.index(st.session_state.get("b3", "Valentina")), key="sel_b3")
    b4 = st.selectbox("Pick 4 (Blue)", hero_list, index=hero_list.index(st.session_state.get("b4", "Ixia")), key="sel_b4")
    b5 = st.selectbox("Pick 5 (Blue)", hero_list, index=hero_list.index(st.session_state.get("b5", "Diggie")), key="sel_b5")

with col_red:
    st.markdown("### 🔴 RED TEAM PICKS")
    r1 = st.selectbox("Pick 1 (Red)", hero_list, index=hero_list.index(st.session_state.get("r1", "Dyrroth")), key="sel_r1")
    r2 = st.selectbox("Pick 2 (Red)", hero_list, index=hero_list.index(st.session_state.get("r2", "Hayabusa")), key="sel_r2")
    r3 = st.selectbox("Pick 3 (Red)", hero_list, index=hero_list.index(st.session_state.get("r3", "Kadita")), key="sel_r3")
    r4 = st.selectbox("Pick 4 (Red)", hero_list, index=hero_list.index(st.session_state.get("r4", "Bruno")), key="sel_r4")
    r5 = st.selectbox("Pick 5 (Red)", hero_list, index=hero_list.index(st.session_state.get("r5", "Kaja")), key="sel_r5")

# Ban Phase Multi-Select
st.markdown("### 🚫 TOURNAMENT BAN PHASE")
default_bans = st.session_state.get("bans", ["Joy", "Wanwan", "Nolan"])
selected_bans = st.multiselect("Daftar Hero yang Di-Ban (Maks 10 Hero):", hero_list, default=[b for b in default_bans if b in hero_list], max_selections=10)

blue_picks = [b1, b2, b3, b4, b5]
red_picks = [r1, r2, r3, r4, r5]

# Validation
is_valid, validation_errors = validate_draft(blue_picks, red_picks, selected_bans)

st.markdown("---")
btn_predict = st.button("🔮 Prediksi Kemenangan Draf (XGBoost)", type="primary", use_container_width=True)

if not is_valid:
    for err in validation_errors:
        st.error(f"⚠️ **Aturan Draf Dilanggar**: {err}")

if btn_predict:
    if not is_valid:
        st.stop()

    model, meta = load_xgboost_model()
    if model is None:
        st.warning("⚠️ **XGBoost artifact belum tersedia**. Pastikan `app/models/artifacts/xgboost_draft_model.json` telah dibangun melalui `python scripts/train_e08_xgboost.py`.")
    else:
        with st.spinner("Mengekstraksi 20 fitur diferensial dan menjalankan inferensi XGBoost..."):
            pred = predict_draft_win_rate(blue_picks, red_picks, selected_bans, target_patch)

        st.subheader("🎯 Hasil Prediksi Probabilitas Kemenangan Draf")
        res_col1, res_col2, res_col3 = st.columns([2, 2, 2])

        p_blue = pred["blue_win_prob"]
        p_red = pred["red_win_prob"]
        winner = pred["predicted_winner"]
        conf = pred["confidence"]

        with res_col1:
            st.metric("🔵 Blue Side Win Prob", f"{p_blue:.1%}")
        with res_col2:
            st.metric("🔴 Red Side Win Prob", f"{p_red:.1%}")
        with res_col3:
            st.metric("🏆 Predicted Winner", winner, f"Confidence: {conf:.1%}")

        # Visual Progress Bar
        st.progress(p_blue, text=f"Dominasi Draf: Blue ({p_blue:.1%}) vs Red ({p_red:.1%})")

        st.divider()

        # Top Contributing Features (Feature Importance)
        st.subheader("🔍 Analisis Fitur Penentu (Feature Importance Breakdown)")
        st.caption("Fitur diferensial yang paling berkontribusi terhadap prediksi model XGBoost pada draf ini:")

        top_feat = pred["top_features"]
        df_feat = pd.DataFrame(top_feat)
        df_feat.columns = ["Nama Fitur Diferensial", "Nilai Draf Aktual", "Tingkat Pengaruh (Importance)"]

        fc1, fc2 = st.columns([3, 2])
        with fc1:
            st.dataframe(df_feat, use_container_width=True)
        with fc2:
            st.markdown("""
            **Interpretasi Fitur Utama**:
            - **`blue_counter_hits` / `red_counter_hits`**: Jumlah interaksi counter pick antar-hero dari data historis.
            - **`diff_avg_pro_wr`**: Selisih rata-rata win rate pro player pada turnamen resmi.
            - **`diff_total_base_hp` & `phys_atk`**: Keunggulan statistik dasar tim di fase awal permainan (*early game*).
            - **`diff_meta_strength`**: Akumulasi bobot tier (Tier S=5, A=4, B=3, C=2, D=1).
            """)
