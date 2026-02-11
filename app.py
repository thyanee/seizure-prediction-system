import streamlit as st
import pandas as pd
import time
import os
import tempfile
import shutil
from datetime import datetime
import matplotlib.pyplot as plt
from modules.data_handler import load_csv, validate_data
from modules.predictor import load_model, predict
from modules.alert_manager import trigger_alert
from modules.preprocessing import preprocess_data

st.set_page_config(page_title="Seizure Forecasting System", layout="wide")

# Custom CSS styling
st.markdown("""
    <style>
        .main {
            background-color:#000000;
        }
        h1, h2, h3 {
            color: #2c3e50;
        }
        .stButton > button {
            background-color: #0056b3;
            color: white;
            font-weight: bold;
            border-radius: 8px;
            padding: 10px 20px;
        }
        .stButton > button:hover {
            background-color: #003d80;
        }
    </style>
""", unsafe_allow_html=True)

# Header Layout
col1, col2 = st.columns([1, 6])
with col1:
    st.image("https://cdn-icons-png.flaticon.com/512/4500/4500949.png", width=60)
with col2:
    st.markdown("""
    <h1 style='margin-bottom: 0;'>⚡ Real-Time Epileptic Seizure Forecasting</h1>
    <p style='margin-top: 0; color: #555;'>Using machine learning to monitor and alert based on EEG signal segments</p>
    """, unsafe_allow_html=True)

# st.image("https://media.giphy.com/media/l3nWhI38IWDofyDrW/giphy.gif", caption="Simulated EEG Signal Processing", use_container_width=True)


with st.expander("ℹ️ How it works"):
    st.markdown("""
    - Upload EEG voltage data (.csv) with 178 features per segment
    - View each segment's waveform and prediction in real time
    - If a seizure is forecasted, an SMS alert is sent
    - At the end, download a zipped report of the session
    """)

# File uploader
st.markdown("### 📁 Upload EEG Data (CSV format)")
uploaded_file = st.file_uploader("Upload transformed voltage data", type=["csv"])

if uploaded_file:
    try:
        df = load_csv(uploaded_file)
        validate_data(df)
        st.success("✅ Data loaded and validated successfully!")

        # Preprocess before prediction
        df_processed = preprocess_data(df)

        if st.button("🚀 Start Real-Time Forecasting"):
            st.subheader("📊 EEG Segment Visualization & Forecast")
            chart_area = st.empty()
            result_area = st.empty()
            alert_area = st.empty()

            # Load model
            model = load_model(r"Models/best_model.pkl")

            # Temporary directory to save plots
            temp_dir = tempfile.mkdtemp()

            # Predict
            predictions, _ = predict(model, df_processed)
            y_min = df.drop('y', axis=1).min().min() if 'y' in df.columns else df.min().min()
            y_max = df.drop('y', axis=1).max().max() if 'y' in df.columns else df.max().max()

            seizure_detected = False
            flag = False

            for i in range(len(df)):
                signal = df.iloc[i, :-1] if 'y' in df.columns else df.iloc[i]
                pred = predictions[i]

                timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

                fig, ax = plt.subplots(figsize=(7, 2.5))
                color = 'red' if pred == 1 else 'blue'
                ax.plot(signal, color=color, linewidth=2)
                ax.set_ylim([y_min, y_max])
                ax.set_title(f"EEG Segment {i+1}/{len(df)} | Time: {timestamp}", fontsize=10)
                ax.set_xlabel("Time (samples)", fontsize=9)
                ax.set_ylabel("Voltage (μV)", fontsize=9)
                ax.grid(True, linestyle='--', linewidth=0.5, alpha=0.7)
                chart_area.pyplot(fig)

                filename = f"segment_{i+1:03d}_{timestamp.replace(':', '-')}.png"
                fig_path = os.path.join(temp_dir, filename)
                fig.savefig(fig_path)
                plt.close(fig)

                label = f"Seizure Detected at {timestamp}" if pred == 1 else "Normal"
                result_area.markdown(f"**Segment {i+1}/{len(df)}** — Prediction: **{label}**")

                if pred == 1 and not flag:
                    flag = True
                    seizure_detected = True
                    message = (
                        "🚨 CODE BLUE: Seizure Forecasted\n"
                        "Patient ID: 11321\n"
                        f"Timestamp: {timestamp}\n"
                        f"EEG Segment #: {i+1}/{len(df)}\n"
                        "Status: Immediate Attention Required."
                    )
                    message = message.strip()
                    alert_area.markdown(f"""
                    <div style="border-left: 5px solid red; padding: 10px;">
                    <strong style="color:red;">🚨 CODE BLUE: Seizure Forecasted</strong><br>
                    Patient ID: 11321<br>
                    Timestamp: {timestamp}<br>
                    EEG Segment #: {i+1}/{len(df)}<br>
                    <b>Status:</b> Immediate Attention Required.
                    </div>
                    """, unsafe_allow_html=True)
                    response = trigger_alert([1], message)

                time.sleep(0.8)

            if not seizure_detected:
                alert_area.success("✅ No seizure forecasted in this session.")

            zip_path = shutil.make_archive(temp_dir, 'zip', temp_dir)
            with open(zip_path, "rb") as f:
                st.download_button("📥 Download EEG Forecast Report (All Plots)", f, file_name="seizure_forecast_report.zip")

    except Exception as e:
        st.error(f"❌ Error: {str(e)}")
