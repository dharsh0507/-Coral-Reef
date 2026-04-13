import streamlit as st
import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report
import warnings
warnings.filterwarnings("ignore")

st.set_page_config(page_title="Coral Reef Restoration AI", layout="wide", page_icon="🪸")

# ── 23 Features ───────────────────────────────────────────────────────────────
FEATURES = [
    "Latitude", "Longitude",
    "Year", "Month", "Day",
    "Temperature_Kelvin", "Temperature_Celsius", "Temperature_C",
    "SSTA", "DHW_Stress", "Hotspot",
    "ONI_Index",
    "Chlorophyll_A_mgm3", "Salinity", "Dissolved_O2",
    "pH", "Nitrate", "Turbidity_NTU",
    "Depth_m", "Distance_to_Shore_km",
    "NDVI", "NDWI",
    "Bleaching_Percent",
]
TARGET = "Damage_State"
# ── Slider bounds (min, max) ──────────────────────────────────────────────────
BOUNDS = {
    "Latitude":             (7.0,   10.0),
    "Longitude":            (77.0,  80.0),
    "Year":                 (2000,  2030),
    "Month":                (1,     12),
    "Day":                  (1,     31),
    "Temperature_Celsius":  (22.0,  35.0),
    "SSTA":                 (-4.0,   4.0),
    "DHW_Stress":           (0.0,   15.0),
    "Hotspot":              (-4.0,   6.0),
    "ONI_Index":            (-3.0,   3.0),
    "Chlorophyll_A_mgm3":   (0.0,    3.0),
    "Salinity":             (30.0,  40.0),
    "Dissolved_O2":         (100.0, 280.0),
    "pH":                   (7.4,    8.6),
    "Nitrate":              (0.0,   20.0),
    "Turbidity_NTU":        (0.0,    5.0),
    "Depth_m":              (1.0,   80.0),
    "Distance_to_Shore_km": (0.0,   80.0),
    "NDVI":                 (-0.6,   0.6),
    "NDWI":                 (-0.6,   0.6),
    "Bleaching_Percent":    (0.0,  100.0),
}

def clamp(val, key):
    lo, hi = BOUNDS[key]
    return float(np.clip(val, lo, hi))

# ── Load & Train ──────────────────────────────────────────────────────────────
@st.cache_resource(show_spinner="Training Random Forest on Gulf of Mannar data (2000–2026)…")
def load_and_train():
    df = pd.read_csv("gulf_mannar_extended_2000_2026 (1).csv")
    df = df.dropna(subset=FEATURES + [TARGET])

    le_target = LabelEncoder()
    y = le_target.fit_transform(df[TARGET])
    X = df[FEATURES].astype(float)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    rf = RandomForestClassifier(
        n_estimators=200, max_depth=15,
        random_state=42, n_jobs=-1, class_weight="balanced"
    )
    rf.fit(X_train, y_train)
    y_pred = rf.predict(X_test)
    acc    = accuracy_score(y_test, y_pred)
    report = classification_report(
        y_test, y_pred,
        target_names=le_target.classes_,
        output_dict=True
    )
    return rf, le_target, acc, report, df

rf, le_target, acc, report, df = load_and_train()

# ── Coral species tolerance ───────────────────────────────────────────────────
SPECIES = {
    "Acropora (Branching)":    {"temp":(26,29), "sal":(34,36), "pH":(8.0,8.3), "depth":(2,15),  "turb":(0,2)},
    "Porites (Massive)":       {"temp":(25,30), "sal":(33,37), "pH":(7.9,8.3), "depth":(5,25),  "turb":(0,3)},
    "Favites (Brain Coral)":   {"temp":(25,29), "sal":(34,36), "pH":(7.9,8.2), "depth":(3,20),  "turb":(0,2.5)},
    "Lobophyllia (Soft)":      {"temp":(24,30), "sal":(33,37), "pH":(7.8,8.3), "depth":(5,30),  "turb":(0,3)},
    "Goniastrea (Encrusting)": {"temp":(26,31), "sal":(34,37), "pH":(8.0,8.4), "depth":(2,18),  "turb":(0,2)},
}

def score_species(temp, sal, ph, depth, turb):
    out = {}
    for name, t in SPECIES.items():
        out[name] = sum([
            t["temp"][0]  <= temp  <= t["temp"][1],
            t["sal"][0]   <= sal   <= t["sal"][1],
            t["pH"][0]    <= ph    <= t["pH"][1],
            t["depth"][0] <= depth <= t["depth"][1],
            t["turb"][0]  <= turb  <= t["turb"][1],
        ])
    return sorted(out.items(), key=lambda x: x[1], reverse=True)

# ── Sidebar – site selector ───────────────────────────────────────────────────
st.sidebar.title("🗺️ Site Selector")
sites        = sorted(df["Site_Name"].unique())
selected_site = st.sidebar.selectbox("Load a known site", ["Custom Input"] + sites)

if selected_site != "Custom Input":
    row = df[df["Site_Name"] == selected_site].iloc[-1]
    D = {k: clamp(float(row[k]), k) for k in [
        "Latitude","Longitude","Temperature_Celsius","Salinity","pH",
        "Dissolved_O2","Chlorophyll_A_mgm3","Turbidity_NTU","Depth_m",
        "DHW_Stress","SSTA","Nitrate","Hotspot","ONI_Index",
        "Distance_to_Shore_km","NDVI","NDWI","Bleaching_Percent"
    ]}
else:
    D = {
        "Latitude":8.9, "Longitude":79.1,
        "Temperature_Celsius":27.5, "Salinity":34.8, "pH":8.1,
        "Dissolved_O2":220.0, "Chlorophyll_A_mgm3":0.8, "Turbidity_NTU":2.0,
        "Depth_m":20.0, "DHW_Stress":0.5, "SSTA":0.0, "Nitrate":5.0,
        "Hotspot":0.0, "ONI_Index":0.0, "Distance_to_Shore_km":20.0,
        "NDVI":-0.1, "NDWI":0.2, "Bleaching_Percent":5.0,
    }

# ── Title ─────────────────────────────────────────────────────────────────────
st.title("🪸 Coral Reef Restoration — AI Site Assessment")
st.caption(f"Random Forest · **23 Features** · Gulf of Mannar 2000–2026 · Model Accuracy **{acc:.1%}**")

tab1, tab2, tab3 = st.tabs(["🔬 Site Assessment", "📊 Dashboard", "ℹ️ Model Info"])

# ══════════════════════════════════════════════════════════════════════════════
with tab1:
    st.subheader("Enter All 23 Site Parameters")
    col1, col2, col3 = st.columns(3)

    with col1:
        st.markdown("**📍 Location**")
        lat = st.number_input("Latitude",  min_value=7.0,  max_value=10.0, value=D["Latitude"],  step=0.0001, format="%.4f")
        lon = st.number_input("Longitude", min_value=77.0, max_value=80.0, value=D["Longitude"], step=0.0001, format="%.4f")

        st.markdown("**📅 Time**")
        year  = st.number_input("Year",  min_value=2000, max_value=2030, value=2024, step=1)
        month = st.slider("Month", 1, 12, 6)
        day   = st.slider("Day",   1, 31, 15)

        st.markdown("**🌡️ Thermal**")
        temp_c  = st.slider("Temperature (°C)",      22.0, 35.0, D["Temperature_Celsius"], 0.1)
        temp_k  = round(temp_c + 273.15, 4)
        ssta    = st.slider("SSTA (°C)",             -4.0,  4.0, D["SSTA"],      0.1)
        dhw     = st.slider("DHW Stress (°C-weeks)",  0.0, 15.0, D["DHW_Stress"],0.1)
        hotspot = st.slider("Hotspot",               -4.0,  6.0, D["Hotspot"],   0.1)

    with col2:
        st.markdown("**🌊 Water Quality**")
        salinity  = st.slider("Salinity (ppt)",        30.0, 40.0,  D["Salinity"],          0.1)
        ph        = st.slider("pH",                     7.4,  8.6,  D["pH"],               0.01)
        do2       = st.slider("Dissolved O₂ (µmol/L)", 100.0,280.0, D["Dissolved_O2"],      1.0)
        chloro    = st.slider("Chlorophyll-A (mg/m³)",  0.0,  3.0,  D["Chlorophyll_A_mgm3"],0.05)
        nitrate   = st.slider("Nitrate (µmol/L)",        0.0, 20.0, D["Nitrate"],            0.1)
        turbidity = st.slider("Turbidity (NTU)",         0.0,  5.0, D["Turbidity_NTU"],      0.1)

        st.markdown("**🌍 Climate**")
        oni = st.slider("ONI Index", -3.0, 3.0, D["ONI_Index"], 0.01)

    with col3:
        st.markdown("**📏 Physical**")
        depth = st.slider("Depth (m)",               1.0, 80.0, D["Depth_m"],              0.5)
        dist  = st.slider("Distance to Shore (km)",  0.0, 80.0, D["Distance_to_Shore_km"], 0.1)

        st.markdown("**🛰️ Remote Sensing (Sentinel-2)**")
        ndvi = st.slider("NDVI", -0.6, 0.6, D["NDVI"], 0.01)
        ndwi = st.slider("NDWI", -0.6, 0.6, D["NDWI"], 0.01)

        st.markdown("**📊 Bleaching Score**")
        blp = st.slider("Bleaching % (current / historical)", 0.0, 100.0, D["Bleaching_Percent"], 0.5)

    st.divider()

    if st.button("🚀 Run AI Assessment", type="primary", use_container_width=True):

        X_in = pd.DataFrame([[
            lat, lon,
            int(year), int(month), int(day),
            temp_k, temp_c, temp_c,
            ssta, dhw, hotspot,
            oni,
            chloro, salinity, do2,
            ph, nitrate, turbidity,
            depth, dist,
            ndvi, ndwi,
            blp
        ]], columns=FEATURES)

        pred_idx   = rf.predict(X_in)[0]
        pred_proba = rf.predict_proba(X_in)[0]
        pred_label = le_target.inverse_transform([pred_idx])[0]
        confidence = pred_proba.max()

        RISK_ICON = {
            "healthy":      "🟢 HEALTHY",
            "watch":        "🟡 WATCH",
            "bleached":     "🟠 BLEACHED",
            "severe_bleach":"🔴 SEVERE BLEACH",
        }
        risk_str = RISK_ICON.get(pred_label, pred_label.upper())

        # ── Metrics ───────────────────────────────────────────────────────────
        st.subheader("Prediction Results")
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Damage State",    risk_str)
        m2.metric("Confidence",      f"{confidence:.1%}")
        m3.metric("DHW Stress",      f"{dhw:.1f} °C-wks")
        m4.metric("Bleaching Score", f"{blp:.0f}%")

        # Probability chart
        st.markdown("**Class Probabilities**")
        prob_df = pd.DataFrame({
            "Class":       le_target.classes_,
            "Probability": pred_proba
        }).set_index("Class").sort_values("Probability", ascending=False)
        st.bar_chart(prob_df, height=180)

        # Feature importance
        st.markdown("**Top 12 Feature Importances**")
        fi = (pd.Series(rf.feature_importances_, index=FEATURES)
                .sort_values(ascending=False)
                .head(12))
        st.bar_chart(fi, height=220)

        st.divider()

        # ── Species Matching ──────────────────────────────────────────────────
        st.subheader("Coral Species Matching")
        matches = score_species(temp_c, salinity, ph, depth, turbidity)

        for rank, (species, score) in enumerate(matches, 1):
            t    = SPECIES[species]
            pct  = score / 5
            icon = "✅" if score == 5 else ("⚠️" if score >= 3 else "❌")
            with st.expander(
                f"{icon} Rank {rank}: **{species}** — {pct:.0%} compatibility ({score}/5 criteria met)",
                expanded=(rank == 1)
            ):
                a, b = st.columns(2)
                def chk(v, lo, hi): return "✅" if lo <= v <= hi else "❌"
                a.write(f"🌡️ Temp {t['temp'][0]}–{t['temp'][1]} °C  → site {temp_c:.1f}°C {chk(temp_c,*t['temp'])}")
                a.write(f"🧂 Salinity {t['sal'][0]}–{t['sal'][1]} ppt  → site {salinity:.1f} {chk(salinity,*t['sal'])}")
                a.write(f"⚗️ pH {t['pH'][0]}–{t['pH'][1]}  → site {ph:.2f} {chk(ph,*t['pH'])}")
                b.write(f"📏 Depth {t['depth'][0]}–{t['depth'][1]} m  → site {depth:.0f}m {chk(depth,*t['depth'])}")
                b.write(f"🌊 Turbidity {t['turb'][0]}–{t['turb'][1]} NTU  → site {turbidity:.1f} {chk(turbidity,*t['turb'])}")

        st.divider()

        # ── Transplantation Guidance ──────────────────────────────────────────
        st.subheader("Fragmentation & Transplantation Guidance")
        best       = matches[0][0]
        d_lo, d_hi = SPECIES[best]["depth"]
        place_d    = min(max(depth, d_lo), d_hi)

        g1, g2 = st.columns(2)
        with g1:
            st.info(
                f"**Recommended Species:** {best}\n\n"
                f"**Fragment Size:** 5–10 cm\n\n"
                f"**Placement Depth:** {place_d:.0f} m\n\n"
                f"**Attachment Method:** Epoxy / Zip ties / Nursery frame\n\n"
                f"**Monitoring:** Weekly for first 4 weeks"
            )
        with g2:
            if pred_label == "severe_bleach":
                st.error("🔴 SEVERE BLEACH RISK — Do NOT transplant. Wait until DHW < 4 °C-weeks and bleaching % < 20.")
            elif pred_label == "bleached":
                st.warning("🟠 BLEACH RISK — Delay transplantation. Use heat-tolerant species only (Porites / Lobophyllia).")
            elif pred_label == "watch":
                st.warning("🟡 WATCH — Conditions marginal. Proceed with caution and monitor SST daily.")
            else:
                st.success("🟢 HEALTHY — Site is suitable for coral transplantation. Proceed with top-ranked species.")

# ══════════════════════════════════════════════════════════════════════════════
with tab2:
    st.subheader("📊 Gulf of Mannar Reef Health Dashboard (2000–2026)")

    m1, m2, m3, m4, m5 = st.columns(5)
    m1.metric("Total Records",         f"{len(df):,}")
    m2.metric("Unique Sites",          df["Site_Name"].nunique())
    m3.metric("Avg Temperature (°C)",  f"{df['Temperature_Celsius'].mean():.1f}")
    m4.metric("Avg Bleaching %",       f"{df['Bleaching_Percent'].mean():.1f}")
    m5.metric("Severe Bleach Events",  f"{(df['Damage_State']=='severe_bleach').sum():,}")

    st.divider()
    r1, r2 = st.columns(2)

    with r1:
        st.markdown("**Damage State Distribution**")
        st.bar_chart(df["Damage_State"].value_counts())

        st.markdown("**Avg Bleaching % by Site**")
        st.bar_chart(
            df.groupby("Site_Name")["Bleaching_Percent"]
              .mean()
              .sort_values(ascending=False)
        )

    with r2:
        st.markdown("**Annual Mean Temperature (°C)**")
        st.line_chart(df.groupby("Year")["Temperature_Celsius"].mean())

        st.markdown("**Annual Mean DHW Stress**")
        st.line_chart(df.groupby("Year")["DHW_Stress"].mean())

    st.markdown("**DHW Stress vs Bleaching % (800 random samples)**")
    samp = (df[["DHW_Stress", "Bleaching_Percent"]]
              .dropna()
              .sample(min(800, len(df)), random_state=1))
    st.scatter_chart(samp, x="DHW_Stress", y="Bleaching_Percent")

    st.markdown("**ENSO Phase Distribution**")
    st.bar_chart(df["ENSO_Phase"].value_counts())

# ══════════════════════════════════════════════════════════════════════════════
with tab3:
    st.subheader("ℹ️ Model & Methodology")
    c1, c2 = st.columns(2)

    with c1:
        st.markdown(f"""
### 🤖 Random Forest Model
| Parameter | Value |
|-----------|-------|
| Trees | 200 |
| Max Depth | 15 |
| Class Weighting | Balanced |
| Test Accuracy | **{acc:.1%}** |
| Features | **23** |
| Target Classes | healthy / watch / bleached / severe_bleach |

### 📋 All 23 Features
| # | Feature | Category |
|---|---------|----------|
| 1 | Latitude | Location |
| 2 | Longitude | Location |
| 3 | Year | Time |
| 4 | Month | Time |
| 5 | Day | Time |
| 6 | Temperature_Kelvin | Thermal |
| 7 | Temperature_Celsius | Thermal |
| 8 | Temperature_C | Thermal |
| 9 | SSTA | Thermal |
| 10 | DHW_Stress | Thermal |
| 11 | Hotspot | Thermal |
| 12 | ONI_Index | Climate |
| 13 | Chlorophyll_A_mgm3 | Water Quality |
| 14 | Salinity | Water Quality |
| 15 | Dissolved_O2 | Water Quality |
| 16 | pH | Water Quality |
| 17 | Nitrate | Water Quality |
| 18 | Turbidity_NTU | Water Quality |
| 19 | Depth_m | Physical |
| 20 | Distance_to_Shore_km | Physical |
| 21 | NDVI | Remote Sensing |
| 22 | NDWI | Remote Sensing |
| 23 | Bleaching_Percent | Scoring |
        """)

    with c2:
        st.markdown("""
### 🛰️ Satellite Data Sources
| Source | Parameters | Cadence |
|--------|-----------|---------| 
| **Sentinel-2 (ESA)** | NDVI, NDWI, turbidity, depth | 5 days |
| **NOAA Coral Reef Watch** | SST, SSTA, DHW, Hotspot | Daily |
| **Copernicus Marine** | Salinity, currents, O₂ | Daily |

### 🪸 Coral Fragmentation Workflow
1. **Donor Assessment** — Stress-free, disease-free corals only
2. **Satellite Extraction** — 23 features pulled automatically
3. **RF Prediction** — Damage state + confidence score
4. **Species Matching** — Tolerance-based ranking (5 criteria)
5. **Fragmentation** — 5–10 cm cuts, epoxy/zip-tie attachment
6. **Placement** — Correct depth for light & flow
7. **Monitoring** — Weekly check for growth/bleaching/detachment

### ✅ Ideal Transplantation Conditions
| Parameter | Ideal Range |
|-----------|------------|
| Temperature | 26–29 °C |
| Salinity | 34–36 ppt |
| pH | 8.0–8.3 |
| DHW Stress | < 4 °C-weeks |
| Bleaching % | < 20% |
| Turbidity | < 2 NTU |
        """)

        st.markdown("### 📈 Per-Class F1 Scores")
        f1_data = {
            k: round(v["f1-score"], 3)
            for k, v in report.items()
            if k in list(le_target.classes_)
        }
        st.bar_chart(pd.Series(f1_data))
