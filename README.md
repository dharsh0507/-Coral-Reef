# 🪸 Coral Reef Restoration AI

An AI-powered coral reef site assessment and species matching platform built with **Random Forest** and **Streamlit**.

## 📌 Overview
Uses **23 satellite + in-situ features** from the Gulf of Mannar (2000–2026) to:
- Predict coral **damage state** (healthy / watch / bleached / severe bleach)
- Match best-fit **coral species** for transplantation
- Provide **fragmentation & placement guidance**

## 🛰️ Data Sources
| Source | Parameters |
|--------|-----------|
| Sentinel-2 (ESA) | NDVI, NDWI, turbidity, depth |
| NOAA Coral Reef Watch | SST, SSTA, DHW Stress, Hotspot |
| Copernicus Marine | Salinity, Dissolved O₂, currents |

## 🤖 Model
- **Algorithm:** Random Forest Classifier (200 trees)
- **Features:** 23 (location, thermal, water quality, remote sensing, bleaching score)
- **Target:** Damage State — 4 classes

## 🚀 Run Locally
```bash
pip install -r requirements.txt
streamlit run app.py
```

## 📦 Requirements
- streamlit
- pandas
- numpy
- scikit-learn
