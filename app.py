import streamlit as st
import numpy as np
import pandas as pd
import joblib
import plotly.graph_objects as go
import plotly.express as px
from fpdf import FPDF
import os
import datetime
import tempfile

# ══════════════════════════════════════════════════════════════
#  PATHS
# ══════════════════════════════════════════════════════════════
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
model   = joblib.load(os.path.join(BASE_DIR, "model.pkl"))
scaler  = joblib.load(os.path.join(BASE_DIR, "scaler.pkl"))
le      = joblib.load(os.path.join(BASE_DIR, "label_encoder.pkl"))

# ══════════════════════════════════════════════════════════════
#  TRANSLATIONS  (English / Bengali)
# ══════════════════════════════════════════════════════════════
T = {
    "en": {
        "title":        "🌾 Crop Recommendation System",
        "subtitle":     "AI-powered smart farming advisor",
        "lang_label":   "Language / ভাষা",
        "tab1": "🌱 Recommend Crop",
        "tab2": "📊 Soil Analysis",
        "tab3": "📅 Season Guide",
        "tab4": "ℹ️ About",
        "soil_header":  "Enter Soil & Climate Data",
        "N":  "Nitrogen (N) — kg/ha",
        "P":  "Phosphorus (P) — kg/ha",
        "K":  "Potassium (K) — kg/ha",
        "temp": "Temperature (°C)",
        "humidity": "Humidity (%)",
        "ph": "Soil pH",
        "rainfall": "Rainfall (mm)",
        "predict_btn":  "🔍 Get Recommendation",
        "result_header":"✅ Recommended Crop",
        "confidence":   "Model Confidence",
        "top3":         "Top 3 Alternatives",
        "fertilizer":   "🧪 Fertilizer Advice",
        "season":       "📅 Best Season",
        "export_btn":   "📄 Export PDF Report",
        "export_success": "✅ Report ready! Click below to download.",
    },
    "bn": {
        "title":        "🌾 ফসল সুপারিশ সিস্টেম",
        "subtitle":     "AI-চালিত স্মার্ট কৃষি উপদেষ্টা",
        "lang_label":   "Language / ভাষা",
        "tab1": "🌱 ফসল সুপারিশ",
        "tab2": "📊 মাটি বিশ্লেষণ",
        "tab3": "📅 মৌসুম গাইড",
        "tab4": "ℹ️ সম্পর্কে",
        "soil_header":  "মাটি ও আবহাওয়ার তথ্য দিন",
        "N":  "নাইট্রোজেন (N) — কেজি/হেক্টর",
        "P":  "ফসফরাস (P) — কেজি/হেক্টর",
        "K":  "পটাশিয়াম (K) — কেজি/হেক্টর",
        "temp": "তাপমাত্রা (°C)",
        "humidity": "আর্দ্রতা (%)",
        "ph": "মাটির pH",
        "rainfall": "বৃষ্টিপাত (মিমি)",
        "predict_btn":  "🔍 সুপারিশ পান",
        "result_header":"✅ সুপারিশকৃত ফসল",
        "confidence":   "মডেলের আস্থা",
        "top3":         "শীর্ষ ৩টি বিকল্প",
        "fertilizer":   "🧪 সার পরামর্শ",
        "season":       "📅 সেরা মৌসুম",
        "export_btn":   "📄 PDF রিপোর্ট রপ্তানি করুন",
        "export_success": "✅ রিপোর্ট প্রস্তুত! নিচে ক্লিক করুন।",
    }
}

# ══════════════════════════════════════════════════════════════
#  CROP KNOWLEDGE BASE
# ══════════════════════════════════════════════════════════════
CROP_INFO = {
    "rice": {
        "emoji": "🌾", "color": "#f0c040",
        "season": {"en": "Kharif (June – November)", "bn": "খরিফ (জুন – নভেম্বর)"},
        "fertilizer": {
            "en": "Apply Urea (46% N) @ 100–120 kg/ha. Use DAP for Phosphorus. Add Potash (MOP) @ 60 kg/ha. Split urea into 3 doses: basal, tillering, panicle.",
            "bn": "ইউরিয়া (46% N) @ ১০০–১২০ কেজি/হেক্টর প্রয়োগ করুন। ফসফরাসের জন্য DAP ব্যবহার করুন। পটাশ (MOP) @ ৬০ কেজি/হেক্টর যোগ করুন।"
        },
        "npk_ideal": [80, 45, 45],
    },
    "jute": {
        "emoji": "🌿", "color": "#78a832",
        "season": {"en": "Kharif (March – July)", "bn": "খরিফ (মার্চ – জুলাই)"},
        "fertilizer": {
            "en": "Apply Urea @ 80 kg/ha. Use SSP for Phosphorus @ 150 kg/ha. Add MOP @ 50 kg/ha. Apply at sowing and 30 days after.",
            "bn": "ইউরিয়া @ ৮০ কেজি/হেক্টর প্রয়োগ করুন। ফসফরাসের জন্য SSP @ ১৫০ কেজি/হেক্টর ব্যবহার করুন।"
        },
        "npk_ideal": [80, 40, 40],
    },
    "wheat": {
        "emoji": "🌾", "color": "#e8c56a",
        "season": {"en": "Rabi (November – March)", "bn": "রবি (নভেম্বর – মার্চ)"},
        "fertilizer": {
            "en": "Apply NPK @ 120:60:40 kg/ha. Use Zinc Sulphate @ 25 kg/ha if deficient. Split nitrogen — 50% basal, 25% at CRI, 25% at jointing.",
            "bn": "NPK @ ১২০:৬০:৪০ কেজি/হেক্টর প্রয়োগ করুন। ঘাটতি থাকলে জিঙ্ক সালফেট @ ২৫ কেজি/হেক্টর ব্যবহার করুন।"
        },
        "npk_ideal": [100, 50, 40],
    },
    "maize": {
        "emoji": "🌽", "color": "#f5c518",
        "season": {"en": "Kharif (June – Sept) / Rabi (Oct – Feb)", "bn": "খরিফ (জুন–সেপ্ট) / রবি (অক্ট–ফেব্র)"},
        "fertilizer": {
            "en": "Apply NPK @ 120:60:40 kg/ha. Top dress with Urea @ 50 kg/ha at knee-high stage. Micronutrient mix recommended.",
            "bn": "NPK @ ১২০:৬০:৪০ কেজি/হেক্টর প্রয়োগ করুন। হাঁটু উচ্চতায় ইউরিয়া @ ৫০ কেজি/হেক্টর টপ ড্রেস করুন।"
        },
        "npk_ideal": [90, 55, 55],
    },
    "potato": {
        "emoji": "🥔", "color": "#c8a46e",
        "season": {"en": "Rabi (October – February)", "bn": "রবি (অক্টোবর – ফেব্রুয়ারি)"},
        "fertilizer": {
            "en": "High potassium crop. Apply NPK @ 150:100:120 kg/ha. Use FYM @ 20 t/ha before planting. Avoid excess N to prevent foliage over-growth.",
            "bn": "উচ্চ পটাশিয়ামের ফসল। NPK @ ১৫০:১০০:১২০ কেজি/হেক্টর প্রয়োগ করুন।"
        },
        "npk_ideal": [100, 65, 75],
    },
    "tomato": {
        "emoji": "🍅", "color": "#e84040",
        "season": {"en": "Year-round (best: Oct – Feb)", "bn": "সারা বছর (সেরা: অক্টো – ফেব্র)"},
        "fertilizer": {
            "en": "Apply NPK @ 120:80:80 kg/ha. Use Calcium Nitrate to prevent blossom end rot. Foliar spray of Boron @ 0.2% at flowering.",
            "bn": "NPK @ ১২০:৮০:৮০ কেজি/হেক্টর প্রয়োগ করুন। ফুল আসার সময় বোরন @ ০.২% ফোলিয়ার স্প্রে করুন।"
        },
        "npk_ideal": [100, 65, 65],
    },
    "mango": {
        "emoji": "🥭", "color": "#ff8c00",
        "season": {"en": "Perennial (harvest: April – July)", "bn": "বহুবর্ষী (ফসল: এপ্রিল – জুলাই)"},
        "fertilizer": {
            "en": "Apply NPK @ 500g:250g:500g per tree per year. Increase with age. Apply Zinc Sulphate + Boron for fruit quality.",
            "bn": "প্রতি গাছে প্রতি বছর NPK @ ৫০০গ্রা:২৫০গ্রা:৫০০গ্রা প্রয়োগ করুন।"
        },
        "npk_ideal": [35, 20, 35],
    },
    "banana": {
        "emoji": "🍌", "color": "#ffe135",
        "season": {"en": "Year-round (harvest in 12–15 months)", "bn": "সারা বছর (১২–১৫ মাসে ফসল)"},
        "fertilizer": {
            "en": "Heavy feeder. Apply NPK @ 200:60:300 g/plant/year. High K demand. Use FYM @ 10 kg/plant. Split into 4 doses.",
            "bn": "ভারী পুষ্টি গ্রহণকারী। NPK @ ২০০:৬০:৩০০ গ্রাম/গাছ/বছর প্রয়োগ করুন।"
        },
        "npk_ideal": [100, 45, 100],
    },
    "mustard": {
        "emoji": "🌻", "color": "#ffe040",
        "season": {"en": "Rabi (October – February)", "bn": "রবি (অক্টোবর – ফেব্রুয়ারি)"},
        "fertilizer": {
            "en": "Apply NPK @ 80:40:40 kg/ha. Sulphur @ 30–40 kg/ha is critical for oil content. Apply Boron @ 1 kg/ha.",
            "bn": "NPK @ ৮০:৪০:৪০ কেজি/হেক্টর প্রয়োগ করুন। তেলের পরিমাণের জন্য সালফার @ ৩০–৪০ কেজি/হেক্টর অপরিহার্য।"
        },
        "npk_ideal": [80, 40, 40],
    },
    "chickpea": {
        "emoji": "🫘", "color": "#c8a050",
        "season": {"en": "Rabi (October – February)", "bn": "রবি (অক্টোবর – ফেব্রুয়ারি)"},
        "fertilizer": {
            "en": "Legume — low N needed. Apply NPK @ 20:50:30 kg/ha. Rhizobium seed treatment essential. Zinc @ 25 kg/ha if deficient.",
            "bn": "লেগুম — কম N প্রয়োজন। NPK @ ২০:৫০:৩০ কেজি/হেক্টর প্রয়োগ করুন। রাইজোবিয়াম বীজ শোধন অপরিহার্য।"
        },
        "npk_ideal": [30, 55, 35],
    },
    "lentil": {
        "emoji": "🫘", "color": "#a0784a",
        "season": {"en": "Rabi (November – March)", "bn": "রবি (নভেম্বর – মার্চ)"},
        "fertilizer": {
            "en": "Apply NPK @ 20:40:20 kg/ha. Rhizobium inoculant for N-fixation. Molybdenum spray @ 0.5% at flowering.",
            "bn": "NPK @ ২০:৪০:২০ কেজি/হেক্টর প্রয়োগ করুন। N-স্থিরীকরণের জন্য রাইজোবিয়াম ইনোকুলেন্ট ব্যবহার করুন।"
        },
        "npk_ideal": [20, 45, 30],
    },
    "sugarcane": {
        "emoji": "🎋", "color": "#50c878",
        "season": {"en": "Spring (Feb – Mar planting, harvest 10–12 months)", "bn": "বসন্ত (ফেব্র–মার্চ রোপণ, ১০–১২ মাসে ফসল)"},
        "fertilizer": {
            "en": "High N crop. Apply NPK @ 250:100:100 kg/ha. Split N into 3 doses. Apply FYM @ 25 t/ha. Iron/Zinc micronutrients.",
            "bn": "উচ্চ N ফসল। NPK @ ২৫০:১০০:১০০ কেজি/হেক্টর প্রয়োগ করুন।"
        },
        "npk_ideal": [125, 55, 80],
    },
    "cotton": {
        "emoji": "🌸", "color": "#f0f0f0",
        "season": {"en": "Kharif (April – November)", "bn": "খরিফ (এপ্রিল – নভেম্বর)"},
        "fertilizer": {
            "en": "Apply NPK @ 120:60:60 kg/ha. Boron @ 1 kg/ha prevents boll drop. Potassium critical for fiber quality.",
            "bn": "NPK @ ১২০:৬০:৬০ কেজি/হেক্টর প্রয়োগ করুন। বোরন @ ১ কেজি/হেক্টর বল ঝরা রোধ করে।"
        },
        "npk_ideal": [100, 55, 55],
    },
    "coconut": {
        "emoji": "🥥", "color": "#8b6914",
        "season": {"en": "Perennial (harvest year-round)", "bn": "বহুবর্ষী (সারা বছর ফসল)"},
        "fertilizer": {
            "en": "Apply NPK @ 500:320:1200 g/palm/year. Very high K demand. Chlorine from MOP beneficial. Magnesium important.",
            "bn": "NPK @ ৫০০:৩২০:১২০০ গ্রাম/তাল/বছর প্রয়োগ করুন। খুব বেশি K প্রয়োজন।"
        },
        "npk_ideal": [35, 22, 65],
    },
    "papaya": {
        "emoji": "🍈", "color": "#ff7518",
        "season": {"en": "Year-round (harvest in 9–11 months)", "bn": "সারা বছর (৯–১১ মাসে ফসল)"},
        "fertilizer": {
            "en": "Apply NPK @ 200:200:400 g/plant. Split into monthly doses. FYM @ 20 kg/pit at planting. Boron for fruit set.",
            "bn": "NPK @ ২০০:২০০:৪০০ গ্রাম/গাছ প্রয়োগ করুন। মাসিক ডোজে বিভক্ত করুন।"
        },
        "npk_ideal": [60, 45, 60],
    },
}

SEASON_CALENDAR = {
    "en": {
        "Kharif (June–Nov)":   ["rice", "jute", "maize", "cotton", "sugarcane"],
        "Rabi (Oct–Mar)":      ["wheat", "mustard", "potato", "chickpea", "lentil"],
        "Zaid / Year-round":   ["tomato", "papaya", "banana"],
        "Perennial":           ["mango", "coconut"],
    },
    "bn": {
        "খরিফ (জুন–নভেম্বর)":  ["rice", "jute", "maize", "cotton", "sugarcane"],
        "রবি (অক্টো–মার্চ)":   ["wheat", "mustard", "potato", "chickpea", "lentil"],
        "জায়েদ / সারা বছর":   ["tomato", "papaya", "banana"],
        "বহুবর্ষী":             ["mango", "coconut"],
    }
}

# ══════════════════════════════════════════════════════════════
#  PDF GENERATION
# ══════════════════════════════════════════════════════════════
def generate_pdf(lang, crop, confidence, top3, inputs, fertilizer, season):
    pdf = FPDF()
    pdf.add_page()
    pdf.set_auto_page_break(auto=True, margin=15)

    # Header
    pdf.set_fill_color(34, 139, 34)
    pdf.rect(0, 0, 210, 30, 'F')
    pdf.set_font("Helvetica", "B", 20)
    pdf.set_text_color(255, 255, 255)
    pdf.cell(0, 15, "", ln=True)
    pdf.cell(0, 10, "  Crop Recommendation Report", ln=True)
    pdf.set_text_color(0, 0, 0)

    # Date
    pdf.set_font("Helvetica", "", 10)
    pdf.set_text_color(100, 100, 100)
    pdf.cell(0, 8, f"Generated: {datetime.datetime.now().strftime('%d %B %Y, %I:%M %p')}", ln=True)
    pdf.ln(4)

    # Result box
    pdf.set_fill_color(235, 255, 235)
    pdf.set_draw_color(34, 139, 34)
    pdf.set_line_width(0.5)
    pdf.rect(10, pdf.get_y(), 190, 22, 'DF')
    pdf.set_font("Helvetica", "B", 14)
    pdf.set_text_color(0, 100, 0)
    info = CROP_INFO.get(crop, {})
    emoji = info.get("emoji", "🌱")
    pdf.cell(0, 8, "", ln=True)
    pdf.cell(0, 10, f"  Recommended Crop: {crop.upper()}  {emoji}  |  Confidence: {confidence:.1f}%", ln=True)
    pdf.set_text_color(0, 0, 0)
    pdf.ln(6)

    # Soil inputs
    pdf.set_font("Helvetica", "B", 12)
    pdf.set_fill_color(245, 245, 245)
    pdf.cell(0, 8, "Soil & Climate Input Data", ln=True, fill=True)
    pdf.set_font("Helvetica", "", 11)
    labels = ["Nitrogen (N)", "Phosphorus (P)", "Potassium (K)",
              "Temperature", "Humidity", "Soil pH", "Rainfall"]
    units  = ["kg/ha", "kg/ha", "kg/ha", "°C", "%", "", "mm"]
    for lbl, val, unit in zip(labels, inputs, units):
        pdf.cell(95, 7, f"  {lbl}:", border=0)
        pdf.cell(95, 7, f"{val:.1f} {unit}", ln=True)
    pdf.ln(4)

    # Fertilizer
    pdf.set_font("Helvetica", "B", 12)
    pdf.set_fill_color(245, 245, 245)
    pdf.cell(0, 8, "Fertilizer Recommendation", ln=True, fill=True)
    pdf.set_font("Helvetica", "", 10)
    pdf.multi_cell(0, 6, fertilizer)
    pdf.ln(4)

    # Season
    pdf.set_font("Helvetica", "B", 12)
    pdf.set_fill_color(245, 245, 245)
    pdf.cell(0, 8, "Best Growing Season", ln=True, fill=True)
    pdf.set_font("Helvetica", "", 11)
    pdf.cell(0, 7, f"  {season}", ln=True)
    pdf.ln(4)

    # Top 3
    pdf.set_font("Helvetica", "B", 12)
    pdf.set_fill_color(245, 245, 245)
    pdf.cell(0, 8, "Top 3 Alternative Crops", ln=True, fill=True)
    pdf.set_font("Helvetica", "", 11)
    for i, (c, p) in enumerate(top3, 1):
        pdf.cell(0, 7, f"  {i}. {c.capitalize()}  —  {p:.1f}%", ln=True)
    pdf.ln(6)

    # Footer
    pdf.set_font("Helvetica", "I", 9)
    pdf.set_text_color(120, 120, 120)
    pdf.multi_cell(0, 5, "⚠ This report is AI-generated for advisory purposes only. "
                          "Consult your local agricultural extension officer before making farming decisions.")

    tmp = tempfile.NamedTemporaryFile(delete=False, suffix=".pdf")
    pdf.output(tmp.name)
    return tmp.name


# ══════════════════════════════════════════════════════════════
#  PAGE CONFIG
# ══════════════════════════════════════════════════════════════
st.set_page_config(
    page_title="Crop Recommendation System",
    page_icon="🌾",
    layout="wide"
)

st.markdown("""
<style>
    .main { padding: 0rem 1rem; }
    .stTabs [data-baseweb="tab"] { font-size: 15px; font-weight: 600; }
    .metric-card {
        background: linear-gradient(135deg, #1a472a, #2d6a4f);
        border-radius: 12px; padding: 1rem 1.5rem;
        color: white; text-align: center;
    }
    .result-card {
        background: linear-gradient(135deg, #e8f5e9, #c8e6c9);
        border-radius: 14px; padding: 1.5rem;
        border-left: 6px solid #2e7d32;
        margin: 1rem 0;
    }
    .fertilizer-card {
        background: #fff8e1; border-radius: 10px;
        padding: 1rem; border-left: 4px solid #f9a825;
        margin: 0.5rem 0;
    }
    .season-card {
        background: #e3f2fd; border-radius: 10px;
        padding: 1rem; border-left: 4px solid #1976d2;
        margin: 0.5rem 0;
    }
</style>
""", unsafe_allow_html=True)

# ══════════════════════════════════════════════════════════════
#  SIDEBAR — Language + Info
# ══════════════════════════════════════════════════════════════
with st.sidebar:
    st.image("https://img.icons8.com/color/96/000000/wheat.png", width=80)
    lang_choice = st.radio("🌐 Language / ভাষা", ["English", "বাংলা"])
    lang = "en" if lang_choice == "English" else "bn"
    t = T[lang]

    st.markdown("---")
    st.markdown("### 📌 About")
    if lang == "en":
        st.info("AI model trained on 2190 crop samples. Covers 15 major Indian crops. 91% accuracy.")
    else:
        st.info("২১৯০টি ফসলের নমুনায় প্রশিক্ষিত AI মডেল। ১৫টি প্রধান ভারতীয় ফসল। ৯১% নির্ভুলতা।")

    st.markdown("---")
    st.markdown("**Supported Crops / সমর্থিত ফসল:**")
    crops_list = [f"{CROP_INFO[c]['emoji']} {c.capitalize()}" for c in CROP_INFO]
    for i in range(0, len(crops_list), 2):
        cols = st.columns(2)
        cols[0].write(crops_list[i])
        if i+1 < len(crops_list):
            cols[1].write(crops_list[i+1])

# ══════════════════════════════════════════════════════════════
#  MAIN HEADER
# ══════════════════════════════════════════════════════════════
st.markdown(f"<h1 style='color:#2e7d32;'>{t['title']}</h1>", unsafe_allow_html=True)
st.markdown(f"<p style='color:#555; font-size:16px;'>{t['subtitle']}</p>", unsafe_allow_html=True)
st.markdown("---")

tab1, tab2, tab3, tab4 = st.tabs([t["tab1"], t["tab2"], t["tab3"], t["tab4"]])

# ══════════════════════════════════════════════════════════════
#  TAB 1 — RECOMMENDATION
# ══════════════════════════════════════════════════════════════
with tab1:
    st.subheader(t["soil_header"])

    col1, col2, col3, col4 = st.columns(4)
    with col1:
        N    = st.slider(t["N"],        0, 200, 80)
        P    = st.slider(t["P"],        0, 150, 45)
    with col2:
        K    = st.slider(t["K"],        0, 200, 45)
        temp = st.slider(t["temp"],     0.0, 50.0, 26.0, 0.5)
    with col3:
        humidity = st.slider(t["humidity"], 0.0, 100.0, 70.0, 0.5)
        ph   = st.slider(t["ph"],       3.0, 9.0, 6.5, 0.1)
    with col4:
        rainfall = st.slider(t["rainfall"], 0.0, 400.0, 120.0, 5.0)

    st.markdown("")
    predict_clicked = st.button(t["predict_btn"], type="primary", use_container_width=True)

    if predict_clicked:
        inputs = np.array([[N, P, K, temp, humidity, ph, rainfall]])
        inputs_scaled = scaler.transform(inputs)
        probs = model.predict_proba(inputs_scaled)[0]
        pred_idx = np.argmax(probs)
        pred_crop = le.classes_[pred_idx]
        confidence = probs[pred_idx] * 100

        top3_idx  = np.argsort(probs)[::-1][:3]
        top3      = [(le.classes_[i], probs[i]*100) for i in top3_idx]

        info      = CROP_INFO.get(pred_crop, {})
        fertilizer_text = info.get("fertilizer", {}).get(lang, "N/A")
        season_text     = info.get("season", {}).get(lang, "N/A")

        # ── Result Card ──
        st.markdown(f"""
        <div class='result-card'>
            <h2 style='color:#1b5e20; margin:0;'>
                {info.get('emoji','🌱')} {pred_crop.capitalize()}
            </h2>
            <p style='color:#388e3c; font-size:18px; margin:4px 0;'>
                {t['confidence']}: <b>{confidence:.1f}%</b>
            </p>
        </div>
        """, unsafe_allow_html=True)

        # ── Confidence Gauge ──
        col_g, col_t = st.columns([1.2, 1])
        with col_g:
            fig_gauge = go.Figure(go.Indicator(
                mode="gauge+number",
                value=confidence,
                number={"suffix": "%", "font": {"size": 28}},
                gauge={
                    "axis": {"range": [0, 100]},
                    "bar": {"color": "#2e7d32"},
                    "steps": [
                        {"range": [0,  40], "color": "#ffcdd2"},
                        {"range": [40, 70], "color": "#fff9c4"},
                        {"range": [70,100], "color": "#c8e6c9"},
                    ],
                    "threshold": {"line": {"color": "red", "width": 3}, "value": 90}
                },
                title={"text": t["confidence"], "font": {"size": 14}},
            ))
            fig_gauge.update_layout(height=260, margin=dict(t=30, b=10, l=20, r=20))
            st.plotly_chart(fig_gauge, use_container_width=True)

        with col_t:
            st.markdown(f"#### {t['top3']}")
            colors = ["🥇", "🥈", "🥉"]
            for medal, (c, p) in zip(colors, top3):
                ci = CROP_INFO.get(c, {})
                bar_color = ci.get("color", "#aaa")
                st.markdown(f"{medal} **{c.capitalize()}** — {p:.1f}%")
                st.progress(p / 100)

        st.markdown("---")

        # ── Fertilizer + Season ──
        fc, sc_ = st.columns(2)
        with fc:
            st.markdown(f"<div class='fertilizer-card'><b>{t['fertilizer']}</b><br><br>{fertilizer_text}</div>",
                        unsafe_allow_html=True)
        with sc_:
            st.markdown(f"<div class='season-card'><b>{t['season']}</b><br><br>📅 {season_text}</div>",
                        unsafe_allow_html=True)

        st.markdown("---")

        # ── NPK Comparison Chart ──
        ideal_npk = info.get("npk_ideal", [80, 40, 40])
        fig_npk = go.Figure()
        nutrients = ["N", "P", "K"]
        user_vals = [N, P, K]
        fig_npk.add_trace(go.Bar(name="Your Soil", x=nutrients, y=user_vals,
                                  marker_color="#42a5f5", text=user_vals, textposition="outside"))
        fig_npk.add_trace(go.Bar(name="Ideal for Crop", x=nutrients, y=ideal_npk,
                                  marker_color="#66bb6a", text=ideal_npk, textposition="outside"))
        fig_npk.update_layout(
            title=f"NPK: Your Soil vs Ideal for {pred_crop.capitalize()}",
            barmode="group", height=320,
            margin=dict(t=40, b=20), plot_bgcolor="rgba(0,0,0,0)"
        )
        st.plotly_chart(fig_npk, use_container_width=True)

        # ── PDF Export ──
        st.markdown("---")
        if st.button(t["export_btn"], use_container_width=True):
            pdf_path = generate_pdf(
                lang, pred_crop, confidence, top3,
                [N, P, K, temp, humidity, ph, rainfall],
                fertilizer_text, season_text
            )
            with open(pdf_path, "rb") as f:
                st.success(t["export_success"])
                st.download_button(
                    label="⬇️ Download PDF",
                    data=f,
                    file_name=f"crop_report_{pred_crop}_{datetime.date.today()}.pdf",
                    mime="application/pdf",
                    use_container_width=True
                )

        # Store in session for Tab 2
        st.session_state["last_inputs"]  = [N, P, K, temp, humidity, ph, rainfall]
        st.session_state["last_crop"]    = pred_crop
        st.session_state["last_probs"]   = probs

# ══════════════════════════════════════════════════════════════
#  TAB 2 — SOIL ANALYSIS
# ══════════════════════════════════════════════════════════════
with tab2:
    st.subheader("📊 Soil Analysis & Feature Importance")

    if "last_inputs" not in st.session_state:
        st.info("👈 Run a prediction first in the Recommend Crop tab." if lang == "en"
                else "👈 আগে ফসল সুপারিশ ট্যাবে পূর্বাভাস চালান।")
    else:
        inputs_vals = st.session_state["last_inputs"]
        probs       = st.session_state["last_probs"]
        pred_crop   = st.session_state["last_crop"]

        labels = ["Nitrogen", "Phosphorus", "Potassium", "Temperature", "Humidity", "pH", "Rainfall"]

        # Radar chart
        ideal = CROP_INFO.get(pred_crop, {}).get("npk_ideal", [80,40,40])
        radar_cats = ["N", "P", "K", "Temp", "Humidity", "pH×10", "Rain/10"]
        user_radar = [inputs_vals[0], inputs_vals[1], inputs_vals[2],
                      inputs_vals[3], inputs_vals[4], inputs_vals[5]*10, inputs_vals[6]/10]

        fig_radar = go.Figure()
        fig_radar.add_trace(go.Scatterpolar(r=user_radar, theta=radar_cats,
                                             fill='toself', name='Your Soil',
                                             line_color='#42a5f5'))
        fig_radar.update_layout(
            polar=dict(radialaxis=dict(visible=True)),
            title="Soil Parameter Radar",
            height=350, margin=dict(t=50, b=20)
        )
        st.plotly_chart(fig_radar, use_container_width=True)

        # Feature importance
        fi = model.feature_importances_
        fig_fi = px.bar(
            x=fi, y=labels, orientation='h',
            title="Feature Importance (Model)",
            color=fi, color_continuous_scale="Greens",
            labels={"x": "Importance", "y": "Feature"}
        )
        fig_fi.update_layout(height=320, margin=dict(t=40, b=20),
                              coloraxis_showscale=False,
                              plot_bgcolor="rgba(0,0,0,0)")
        st.plotly_chart(fig_fi, use_container_width=True)

        # Probability bar chart for all crops
        all_crops = [c.capitalize() for c in le.classes_]
        fig_all = px.bar(
            x=all_crops, y=probs*100,
            title="Prediction Confidence — All Crops",
            color=probs*100, color_continuous_scale="Greens",
            labels={"x": "Crop", "y": "Confidence (%)"}
        )
        fig_all.update_layout(height=320, margin=dict(t=40, b=20),
                               coloraxis_showscale=False,
                               plot_bgcolor="rgba(0,0,0,0)")
        st.plotly_chart(fig_all, use_container_width=True)

# ══════════════════════════════════════════════════════════════
#  TAB 3 — SEASON CALENDAR
# ══════════════════════════════════════════════════════════════
with tab3:
    st.subheader("📅 Crop Season Calendar")

    calendar = SEASON_CALENDAR[lang]
    month_map = {
        "en": ["Jan","Feb","Mar","Apr","May","Jun","Jul","Aug","Sep","Oct","Nov","Dec"],
        "bn": ["জানু","ফেব্র","মার্চ","এপ্রিল","মে","জুন","জুলাই","আগস্ট","সেপ্ট","অক্টো","নভে","ডিসে"]
    }

    season_colors = {
        list(calendar.keys())[0]: "#81c784",
        list(calendar.keys())[1]: "#64b5f6",
        list(calendar.keys())[2]: "#ffb74d",
        list(calendar.keys())[3]: "#ba68c8",
    }

    for season_label, crops_in_season in calendar.items():
        color = season_colors.get(season_label, "#aaa")
        crop_str = "  |  ".join([f"{CROP_INFO[c]['emoji']} {c.capitalize()}" for c in crops_in_season])
        st.markdown(f"""
        <div style='background:{color}20; border-left:5px solid {color};
                    border-radius:8px; padding:10px 16px; margin:8px 0;'>
            <b style='font-size:15px;'>{season_label}</b><br>
            <span style='color:#333;'>{crop_str}</span>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("---")
    # Monthly highlight
    current_month = datetime.datetime.now().month - 1
    month_name = month_map[lang][current_month]
    kharif = [0,0,0,0,0,1,1,1,1,0,0,0]
    rabi   = [0,0,1,0,0,0,0,0,0,1,1,1]
    is_k = kharif[current_month]
    is_r = rabi[current_month]

    if lang == "en":
        msg = f"**{month_name}** — "
        if is_k: msg += "🟢 Kharif sowing/growing season"
        elif is_r: msg += "🔵 Rabi sowing/growing season"
        else: msg += "⚪ Transition period"
    else:
        msg = f"**{month_name}** — "
        if is_k: msg += "🟢 খরিফ বপন/চাষের মৌসুম"
        elif is_r: msg += "🔵 রবি বপন/চাষের মৌসুম"
        else: msg += "⚪ পরিবর্তন সময়কাল"

    st.info(msg)

# ══════════════════════════════════════════════════════════════
#  TAB 4 — ABOUT
# ══════════════════════════════════════════════════════════════
with tab4:
    if lang == "en":
        st.markdown("""
        ## About This App
        This AI-powered crop recommendation system helps farmers and agronomists make
        data-driven decisions about which crop to cultivate based on soil and climate conditions.

        ### 🧠 Model Details
        - **Algorithm:** Random Forest Classifier (200 trees)
        - **Training samples:** 2,190 records across 15 crops
        - **Accuracy:** 91% on test set
        - **Features:** N, P, K, Temperature, Humidity, pH, Rainfall

        ### 🌱 Supported Crops
        Rice, Jute, Wheat, Maize, Potato, Tomato, Mango, Banana,
        Mustard, Chickpea, Lentil, Sugarcane, Cotton, Coconut, Papaya

        ### ⚠️ Disclaimer
        This tool is for advisory purposes only. Always consult your local
        Krishi Vigyan Kendra (KVK) or agricultural extension officer before
        making farming decisions.
        """)
    else:
        st.markdown("""
        ## এই অ্যাপ সম্পর্কে
        এই AI-চালিত ফসল সুপারিশ সিস্টেম কৃষক এবং কৃষিবিদদের মাটি ও আবহাওয়ার
        অবস্থার উপর ভিত্তি করে কোন ফসল চাষ করবেন তা নির্ধারণে সাহায্য করে।

        ### 🧠 মডেলের বিবরণ
        - **অ্যালগরিদম:** র‍্যান্ডম ফরেস্ট ক্লাসিফায়ার (২০০ গাছ)
        - **প্রশিক্ষণ নমুনা:** ১৫টি ফসলে ২,১৯০টি রেকর্ড
        - **নির্ভুলতা:** পরীক্ষার সেটে ৯১%
        - **বৈশিষ্ট্য:** N, P, K, তাপমাত্রা, আর্দ্রতা, pH, বৃষ্টিপাত

        ### 🌱 সমর্থিত ফসল
        ধান, পাট, গম, ভুট্টা, আলু, টমেটো, আম, কলা,
        সরিষা, ছোলা, মসুর, আখ, তুলা, নারকেল, পেঁপে

        ### ⚠️ দাবিত্যাগ
        এই সরঞ্জামটি শুধুমাত্র পরামর্শমূলক উদ্দেশ্যে। কৃষি সংক্রান্ত সিদ্ধান্ত নেওয়ার
        আগে সর্বদা আপনার স্থানীয় কৃষি বিশেষজ্ঞের সাথে পরামর্শ করুন।
        """)

    st.markdown("---")
    m1, m2, m3 = st.columns(3)
    with m1:
        st.markdown("<div class='metric-card'><h3>15</h3><p>Crops Supported</p></div>", unsafe_allow_html=True)
    with m2:
        st.markdown("<div class='metric-card'><h3>91%</h3><p>Model Accuracy</p></div>", unsafe_allow_html=True)
    with m3:
        st.markdown("<div class='metric-card'><h3>2</h3><p>Languages</p></div>", unsafe_allow_html=True)       