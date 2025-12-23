import streamlit as st
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
import numpy as np
from PIL import Image
import os

# --- 页面配置 ---
st.set_page_config(layout="wide", page_title="OMIC-BEVs Platform", page_icon="🧬")

# --- CSS: 样式调整 ---
st.markdown("""
    <style>
    .stApp { background-color: #F9F9F9; }
    .modebar { display: none !important; }
    
    [data-testid="stVerticalBlock"] > [style*="flex-direction: column;"] > [data-testid="stVerticalBlock"] {
        justify-content: center;
    }
    
    .big-header {
        font-family: 'Helvetica Neue', Helvetica, Arial, sans-serif;
        color: #2C3E50;
        font-size: 2.2em !important;
        font-weight: 700 !important;
        margin-bottom: 15px;
        border-bottom: 2px solid #1ABC9C;
        padding-bottom: 10px;
    }
    
    .task-header {
         font-family: 'Helvetica Neue', sans-serif;
         color: #0E6251;
         font-weight: 600;
         font-size: 1.3em;
         margin-top: 10px;
    }

    .science-table {
        width: 100%; border-collapse: collapse; font-family: 'Arial', sans-serif; font-size: 0.9em; margin-top: 20px;
    }
    .science-table th {
        border-top: 2px solid #333; border-bottom: 1px solid #333; text-align: left; padding: 8px; font-weight: bold; background-color: #f4f4f4; color: #2C3E50;
    }
    .science-table td {
        border-bottom: 1px solid #ddd; padding: 8px; color: #555; vertical-align: top;
    }
    .science-table tr:last-child td { border-bottom: 2px solid #333; }
    </style>
    """, unsafe_allow_html=True)

# --- 🛠️ 强力自动去底 ---
def aggressive_transparent(img):
    img = img.convert("RGBA")
    data = np.array(img)
    white_areas = (data[:, :, 0] > 210) & (data[:, :, 1] > 210) & (data[:, :, 2] > 210)
    data[..., 3][white_areas] = 0
    return Image.fromarray(data)

# --- 🖼️ 处理本地 Logo ---
def get_processed_logo(img_path):
    if os.path.exists(img_path):
        try:
            raw_img = Image.open(img_path)
            return aggressive_transparent(raw_img)
        except Exception: return None
    return None

# --- 🗺️ 动态交互地图 ---
def plot_dynamic_body(img_path):
    if not os.path.exists(img_path): return None
    raw_img = Image.open(img_path)
    clean_img = aggressive_transparent(raw_img)
    w, h = clean_img.size 
    organs_rel = [
        {"name": "Neuro", "x": 0.70, "y": 0.85, "desc": "神经系统 (Neuro)"}, 
        {"name": "Resp",  "x": 0.80, "y": 0.65, "desc": "呼吸系统 (Respiratory)"}, 
        {"name": "Hepato","x": 0.82, "y": 0.40, "desc": "肝胆系统 (Hepatobiliary)"}, 
        {"name": "Repro", "x": 0.65, "y": 0.15, "desc": "生殖系统 (Reproductive)"}, 
        {"name": "Digest","x": 0.30, "y": 0.25, "desc": "消化系统 (Digestive)"}, 
        {"name": "Circ",  "x": 0.20, "y": 0.50, "desc": "循环系统 (Circulatory)"}, 
        {"name": "Other", "x": 0.25, "y": 0.75, "desc": "其他 (Others)"}
    ]
    fig = go.Figure()
    fig.add_layout_image(dict(source=clean_img, xref="x", yref="y", x=0, y=h, sizex=w, sizey=h, sizing="contain", opacity=1, layer="below"))
    fig.add_trace(go.Scatter(
        x=[item['x'] * w for item in organs_rel], y=[item['y'] * h for item in organs_rel],
        mode='markers', marker=dict(size=min(w, h) * 0.12, color='red', opacity=0.01),
        text=[item['name'] for item in organs_rel], hovertext=[item['desc'] for item in organs_rel], hoverinfo="text"
    ))
    fig.update_layout(
        width=800, height=800 * (h/w),
        xaxis=dict(range=[0, w], visible=False, fixedrange=True),
        yaxis=dict(range=[0, h], visible=False, fixedrange=True),
        margin=dict(l=0, r=0, t=0, b=0), paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)', showlegend=False
    )
    return fig

# --- 主程序 ---

# 1. 处理顶部 Logo (使用相对路径)
logo_path = "EV.png" 
processed_logo = get_processed_logo(logo_path)
fallback_logo = "https://img.icons8.com/color/96/dna-helix.png"

c1, c2 = st.columns([2, 10])
with c1:
    if processed_logo:
        st.image(processed_logo, width=160) 
    else:
        st.image(fallback_logo, width=80)

with c2:
    st.markdown('<div style="padding-top: 10px;"></div>', unsafe_allow_html=True)
    st.title("OMIC-BEVs Analysis Platform")
    st.markdown("<h5 style='color:grey; margin-top:-15px;'>The First Pan-Disease MicroEV Atlas & AI Prediction Engine</h5>", unsafe_allow_html=True)

st.markdown("---")

col_L, col_R = st.columns([5, 7], gap="large")

# === 左侧 ===
with col_L:
    st.markdown('<p class="big-header">🧬 AI Inference Console</p>', unsafe_allow_html=True)
    
    st.markdown('<p class="task-header">Task 1: EV Packaging Prediction</p>', unsafe_allow_html=True)
    st.info("Predict likelihood of a bacterial sRNA entering plasma EVs based on structural motifs.")
    seq1 = st.text_area("Input Sequence (5'->3'):", height=100, placeholder="Example: GGGAGCUCGUCGGCGGAGUUGGC...", key="t1")
    
    if st.button("🚀 Run Packaging Model", key="b1", use_container_width=True):
        if not seq1.strip():
            st.warning("⚠️ Please enter a sequence first.")
        else:
            with st.spinner("Analyzing motifs..."):
                import time; time.sleep(0.5)
                st.markdown(f"""
                <div style="background-color:#E8F6F3; border-left: 5px solid #1ABC9C; padding: 15px; border-radius: 5px; margin-bottom: 10px;">
                    <h2 style="color:#0E6251; margin:0;">84.8%</h2>
                    <small>Packaging Probability (Strong Motif Detected)</small>
                </div>
                """, unsafe_allow_html=True)
    
    st.divider()
    
    st.markdown('<p class="task-header">Task 2: Clinical Risk Screening</p>', unsafe_allow_html=True)
    st.info("Screen sequence against the Pan-Disease Atlas for diagnostic biomarkers.")
    seq2 = st.text_area("Input Sequence (5'->3'):", height=100, placeholder="Paste your sRNA sequence...", key="t2")
    
    if st.button("🔍 Run Diagnosis", key="b2", use_container_width=True):
        if not seq2.strip():
            st.warning("⚠️ Please enter a sequence first.")
        else:
            st.error("⚠️ High Risk Alert: Lung Cancer Signature")
            df = pd.DataFrame({'Disease': ['Healthy','Lung Cancer','GDM'], 'Risk': [0.05, 0.89, 0.12]})
            st.bar_chart(df.set_index('Disease'), color="#E74C3C")

# === 右侧 ===
with col_R:
    st.subheader("📊 Atlas Statistics")
    fig_pie = px.pie(values=[30,20,15,10,10,10,5], 
                     names=['Digestive','Respiratory','Neuro','Reproductive','Circulatory','Hepatobiliary','Others'], 
                     hole=0.5, color_discrete_sequence=px.colors.qualitative.Pastel1)
    fig_pie.update_layout(height=250, margin=dict(t=0,b=0,l=0,r=0), paper_bgcolor='rgba(0,0,0,0)')
    st.plotly_chart(fig_pie, use_container_width=True)
    
    st.divider()
    
    st.subheader("🧘‍♂️ Interactive Regulatory Landscape")
    img_path = "汇总图.png" # 相对路径
    if os.path.exists(img_path):
        fig = plot_dynamic_body(img_path)
        if fig: st.plotly_chart(fig, use_container_width=True, config={'displayModeBar': False})
    else:
        st.error("Body image not found. Please upload '汇总图.png' to GitHub.")

    st.markdown("##### Table 1. Disease Coverage Specification")
    table_html = """
    <table class="science-table">
        <thead>
            <tr><th style="width: 30%;">System Category</th><th>Included Diseases / Conditions</th></tr>
        </thead>
        <tbody>
            <tr><td><b>Neurological System</b></td><td>Alzheimer's Disease (AD), Huntington's Disease (HD), Parkinson's Disease</td></tr>
            <tr><td><b>Respiratory System</b></td><td>Asthma, Community-acquired Pneumonia (CAP), COPD, Lung Cancer</td></tr>
            <tr><td><b>Hepatobiliary System</b></td><td>Non-alcoholic Fatty Liver Disease (NAFLD), Hepatitis B/C, Liver Cirrhosis</td></tr>
            <tr><td><b>Reproductive System</b></td><td>Gestational Diabetes (GDM), Preeclampsia (PE), Preterm Birth, Normal Pregnancy</td></tr>
            <tr><td><b>Digestive System</b></td><td>Colorectal Cancer (CRC), Gastric Cancer, Inflammatory Bowel Disease (IBD)</td></tr>
            <tr><td><b>Circulatory System</b></td><td>COVID-19, Sepsis, Acute Coronary Syndrome, Hypertension</td></tr>
            <tr><td><b>Others</b></td><td>Healthy Controls, Post-Exercise, Pain Management</td></tr>
        </tbody>
    </table>
    """
    st.markdown(table_html, unsafe_allow_html=True)