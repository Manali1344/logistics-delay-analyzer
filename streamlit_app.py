import streamlit as st
import pandas as pd
import numpy as np
from transformers import pipeline
import re
from datetime import datetime

# -------------------------------------------
# ⚙️ Page setup
# -------------------------------------------
st.set_page_config(page_title="Logistics Delay Analyzer (GenAI)", layout="wide")
st.title("📦 Logistics Delay Analyzer (Generative AI)")
st.markdown(
    """
    Upload a **shipment CSV file** and let an open-source AI model analyze delivery delays, 
    customer ratings, and trends — completely **free**, using a local Hugging Face model.
    """
)

# -------------------------------------------
# 🧠 Load Hugging Face model (free & offline)
# -------------------------------------------
@st.cache_resource
def load_model():
    return pipeline("text2text-generation", model="facebook/bart-large-cnn")

insight_gen = load_model()

# -------------------------------------------
# 🧩 Helper function: Safe datetime parsing
# -------------------------------------------
def parse_datetime_mixed(val):
    if pd.isna(val) or str(val).strip() == "":
        return pd.NaT
    s = str(val).strip().replace("-", "/")
    s = re.sub(r"[^0-9/: ]", "", s)
    for fmt in ("%m/%d/%Y %H:%M", "%m/%d/%y %H:%M"):
        try:
            return datetime.strptime(s, fmt)
        except ValueError:
            continue
    return pd.to_datetime(s, errors="coerce")

# -------------------------------------------
# 📊 Main analysis function
# -------------------------------------------
def analyze_data(file):
    try:
        df = pd.read_csv(file, dtype=str)
        df.columns = df.columns.str.strip()

        # Parse dates
        if "created_at" in df.columns and "actual_delivery_time" in df.columns:
            df["created_at"] = df["created_at"].apply(parse_datetime_mixed)
            df["actual_delivery_time"] = df["actual_delivery_time"].apply(parse_datetime_mixed)

        # Convert numeric columns
        for col in ["On time Delivery", "Customer_rating", "Delivery_Time"]:
            if col in df.columns:
                df[col] = pd.to_numeric(df[col], errors="coerce")

        # Delay flag
        if "On time Delivery" in df.columns:
            df["Delayed"] = np.where(df["On time Delivery"] == 1, 0, 1)
        else:
            df["Delayed"] = np.nan

        # Duration
        if {"created_at", "actual_delivery_time"}.issubset(df.columns):
            df["duration_from_ts_min"] = (
                df["actual_delivery_time"] - df["created_at"]
            ).dt.total_seconds() / 60.0

        # KPIs
        total_shipments = len(df)
        delay_rate = df["Delayed"].mean() * 100
        avg_delivery = df["Delivery_Time"].mean()
        avg_rating = df["Customer_rating"].mean()

        # Build summary
        summary = f"""
        Logistics Delay Analysis Summary
        ---------------------------------
        Total Shipments: {total_shipments}
        Average Delivery Time (min): {avg_delivery:.2f}
        Delay Rate (%): {delay_rate:.2f}
        Average Rating: {avg_rating:.2f}
        """

        # Generate insights
        with st.spinner("🤖 Generating AI insights..."):
            prompt = f"""
            Analyze this logistics dataset summary and provide insights on:
            - Causes of delivery delays
            - Monthly or weather patterns
            - 3 data-driven recommendations
            {summary}
            """
            insight = insight_gen(prompt, max_length=300, do_sample=False)[0]["generated_text"]

        return summary, insight

    except Exception as e:
        return None, f"❌ Error analyzing file: {str(e)}"

# -------------------------------------------
# 📤 File uploader
# -------------------------------------------
uploaded_file = st.file_uploader("📁 Upload your logistics dataset (CSV)", type=["csv"])

if uploaded_file is not None:
    summary, insights = analyze_data(uploaded_file)

    if summary:
        st.subheader("📈 Summary Metrics")
        st.code(summary, language="text")

        st.subheader("🧠 AI-Generated Insights")
        st.write(insights)

        # Optional: Download insights
        st.download_button(
            label="💾 Download Insights as Text",
            data=f"{summary}\n\n{insights}",
            file_name="AI_Logistics_Insights.txt",
            mime="text/plain"
        )
    else:
        st.error(insights)
else:
    st.info("👆 Upload your CSV file above to start analysis.")
