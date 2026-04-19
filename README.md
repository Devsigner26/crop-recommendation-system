# 🌾 Crop Recommendation System

An AI-powered smart farming advisor built with **Python**, **Scikit-learn**, and **Streamlit**.

## Features
- 🌱 Recommends the best crop based on soil & climate data
- 🧪 Fertilizer suggestions per crop
- 📅 Season/month-based farming calendar
- 📄 Export results as PDF report
- 🇬🇧 English + 🇧🇩 Bengali language support
- 📊 Interactive charts (radar, gauge, bar)

## Tech Stack
- Python, Scikit-learn (Random Forest)
- Streamlit, Plotly, FPDF2
- 91% model accuracy on 15 Indian crops

## Setup
```bash
pip install -r requirements.txt
python train_model.py
python -m streamlit run app.py
```

## Dataset
2190 samples covering: Rice, Jute, Wheat, Maize, Potato, Tomato,
Mango, Banana, Mustard, Chickpea, Lentil, Sugarcane, Cotton, Coconut, Papaya