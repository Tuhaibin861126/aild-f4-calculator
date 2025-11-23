import streamlit as st
import pandas as pd
import joblib
import plotly.graph_objects as go

# ----------------配置页面----------------
st.set_page_config(
    page_title="AILD 肝硬化风险预测工具",
    page_icon="🩺",
    layout="wide"
)

# ----------------加载模型----------------
@st.cache_resource
def load_model():
    try:
        return joblib.load('aild_cirrhosis_model.pkl')
    except:
        st.error("未找到模型文件，请确保 'aild_cirrhosis_model.pkl' 在同一目录下。")
        return None

model = load_model()

# ----------------CSS样式美化----------------
st.markdown("""
    <style>
    .main {
        background-color: #f5f7f9;
    }
    .stButton>button {
        width: 100%;
        background-color: #4CAF50;
        color: white;
        font-size: 18px;
        height: 60px;
        border-radius: 10px;
    }
    .big-font {
        font-size:24px !important;
        font-weight: bold;
        color: #333;
    }
    .result-card {
        padding: 20px;
        border-radius: 10px;
        box-shadow: 0 4px 6px rgba(0,0,0,0.1);
        background-color: white;
        text-align: center;
    }
    </style>
    """, unsafe_allow_html=True)

# ----------------标题区域----------------
st.title("🩺 AILD 患者肝硬化 (F4) 风险预测模型")
st.markdown("基于 C4, G73, 脾脏情况 (sp) 和 肝脏硬度 (swe) 的多因素预测模型")
st.markdown("---")

# ----------------布局：左侧输入，右侧结果----------------
col1, col2 = st.columns([1, 1.2])

with col1:
    st.markdown("### 📋 请输入患者指标")
    
    with st.container():
        # 输入控件
        c4_val = st.number_input("C4 (补体成分4)", min_value=0.0, max_value=100.0, value=0.20, step=0.01, help="请输入连续变量值")
        g73_val = st.number_input("G73 (相关血清学指标)", min_value=0.0, max_value=500.0, value=96.0, step=0.1, help="请输入连续变量值")
        
        # 脾大是二分类，这里用单选框，更直观
        sp_input = st.radio("脾脏肿大 (Splenomegaly)", options=["无 (No)", "有 (Yes)"], horizontal=True)
        sp_val = 1 if sp_input == "有 (Yes)" else 0
        
        swe_val = st.slider("SWE (肝脏硬度值 kPa)", min_value=0.0, max_value=50.0, value=5.0, step=0.1, help="Shear Wave Elastography")

    predict_btn = st.button("开始预测 / Predict Risk")

with col2:
    st.markdown("### 📊 预测结果分析")
    
    if predict_btn and model:
        # 构造输入数据 DataFrame，列名必须与训练时一致
        input_data = pd.DataFrame([[c4_val, g73_val, sp_val, swe_val]], 
                                  columns=['C4', 'G73', 'sp', 'swe'])
        
        # 预测概率
        probability = model.predict_proba(input_data)[0][1] # 获取类别为1 (F4) 的概率
        risk_percent = probability * 100
        
        # 定义颜色
        if risk_percent < 30:
            color = "green"
            status_text = "低风险 (Low Risk)"
        elif risk_percent < 70:
            color = "orange"
            status_text = "中等风险 (Medium Risk)"
        else:
            color = "red"
            status_text = "高风险 (High Risk)"

        # 绘制仪表盘 (Gauge Chart)
        fig = go.Figure(go.Indicator(
            mode = "gauge+number",
            value = risk_percent,
            domain = {'x': [0, 1], 'y': [0, 1]},
            title = {'text': "肝硬化 (F4) 概率", 'font': {'size': 24}},
            number = {'suffix': "%", 'font': {'color': color}},
            gauge = {
                'axis': {'range': [0, 100], 'tickwidth': 1, 'tickcolor': "darkblue"},
                'bar': {'color': color},
                'bgcolor': "white",
                'borderwidth': 2,
                'bordercolor': "gray",
                'steps': [
                    {'range': [0, 30], 'color': 'rgba(0, 255, 0, 0.1)'},
                    {'range': [30, 70], 'color': 'rgba(255, 165, 0, 0.1)'},
                    {'range': [70, 100], 'color': 'rgba(255, 0, 0, 0.1)'}],
                'threshold': {
                    'line': {'color': "red", 'width': 4},
                    'thickness': 0.75,
                    'value': risk_percent}}))
        
        st.plotly_chart(fig, use_container_width=True)
        
        st.markdown(f"""
        <div class="result-card">
            <h3 style="color:{color}">{status_text}</h3>
            <p>模型预测该患者处于 F4 阶段的概率为 <strong>{risk_percent:.2f}%</strong></p>
        </div>
        """, unsafe_allow_html=True)
    
    else:
        st.info("👈 请在左侧输入数值并点击“开始预测”")
        # 显示一个空的占位图，保持布局美观
        fig_empty = go.Figure(go.Indicator(
            mode = "gauge",
            value = 0,
            domain = {'x': [0, 1], 'y': [0, 1]},
            title = {'text': "等待输入...", 'font': {'size': 20, 'color': 'gray'}},
            gauge = {'axis': {'range': [0, 100]}, 'bar': {'color': "lightgray"}}
        ))
        st.plotly_chart(fig_empty, use_container_width=True)

# ----------------底部声明----------------
st.markdown("---")
st.caption("⚠️ 免责声明：本工具仅基于特定数据集进行机器学习预测，结果仅供科研参考，不能替代医生的临床诊断。")