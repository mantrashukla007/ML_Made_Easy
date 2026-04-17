import streamlit as st
import plotly.graph_objects as go
import pandas as pd
import sys
import os

# This allows importing from the parent directory (frontend)
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from api_client import make_api_request

def data_visualization_page():
    """Data visualization page using backend API"""
    st.title("📊 Data Visualization")
    
    if 'dataset' not in st.session_state or st.session_state.dataset is None:
        st.warning("⚠️ Please upload a dataset first on the main page!")
        return

    df = st.session_state.dataset
    
    # Get column types from session state if available, otherwise from df
    if st.session_state.get('dataset_info'):
        numeric_cols = st.session_state.dataset_info.get('numeric_columns', [])
        categorical_cols = st.session_state.dataset_info.get('categorical_columns', [])
    else:
        numeric_cols = df.select_dtypes(include=['number']).columns.tolist()
        categorical_cols = df.select_dtypes(include=['object', 'category']).columns.tolist()
    
    all_cols = df.columns.tolist()

    st.sidebar.header("🎨 Chart Configuration")
    
    chart_type = st.sidebar.selectbox(
        "Select Chart Type", 
        [
            "Scatter Plot", "Bar Chart", "Histogram", "Box Plot", 
            "Pie Chart", "Correlation Heatmap", "Line Chart"
        ],
        key="viz_chart_type"
    )

    viz_config = {'chart_type': chart_type}

    # --- UI for chart options ---
    if chart_type == "Scatter Plot":
        st.sidebar.subheader("Scatter Plot Options")
        viz_config['x_axis'] = st.sidebar.selectbox("X-axis", numeric_cols, key="scatter_x")
        viz_config['y_axis'] = st.sidebar.selectbox("Y-axis", numeric_cols, index=min(1, len(numeric_cols)-1) if len(numeric_cols) > 1 else 0, key="scatter_y")
        viz_config['color'] = st.sidebar.selectbox("Color by (optional)", [None] + all_cols, key="scatter_color")
        viz_config['size'] = st.sidebar.selectbox("Size by (optional)", [None] + numeric_cols, key="scatter_size")

    elif chart_type == "Bar Chart":
        st.sidebar.subheader("Bar Chart Options")
        viz_config['x_axis'] = st.sidebar.selectbox("X-axis (Categorical)", categorical_cols, key="bar_x")
        viz_config['y_axis'] = st.sidebar.selectbox("Y-axis (Numeric)", numeric_cols, key="bar_y")
        viz_config['color'] = st.sidebar.selectbox("Color by (optional)", [None] + categorical_cols, key="bar_color")

    elif chart_type == "Histogram":
        st.sidebar.subheader("Histogram Options")
        viz_config['x_axis'] = st.sidebar.selectbox("Column", numeric_cols, key="hist_x")
        viz_config['color'] = st.sidebar.selectbox("Color by (optional)", [None] + categorical_cols, key="hist_color")
        viz_config['nbins'] = st.sidebar.slider("Number of bins", 5, 100, 20, key="hist_bins")

    elif chart_type == "Box Plot":
        st.sidebar.subheader("Box Plot Options")
        viz_config['x_axis'] = st.sidebar.selectbox("X-axis (Categorical, optional)", [None] + categorical_cols, key="box_x")
        viz_config['y_axis'] = st.sidebar.selectbox("Y-axis (Numeric)", numeric_cols, key="box_y")
        viz_config['color'] = st.sidebar.selectbox("Color by (optional)", [None] + categorical_cols, key="box_color")

    elif chart_type == "Pie Chart":
        st.sidebar.subheader("Pie Chart Options")
        viz_config['names'] = st.sidebar.selectbox("Categories", categorical_cols, key="pie_names")
        viz_config['values'] = st.sidebar.selectbox("Values (optional)", [None] + numeric_cols, key="pie_values")

    elif chart_type == "Correlation Heatmap":
        st.sidebar.info("This chart shows the correlation matrix for all numeric columns.")
    
    elif chart_type == "Line Chart":
        st.sidebar.subheader("Line Chart Options")
        viz_config['x_axis'] = st.sidebar.selectbox("X-axis", all_cols, key="line_x")
        viz_config['y_axis'] = st.sidebar.multiselect("Y-axis (Numeric)", numeric_cols, default=numeric_cols[0] if numeric_cols else None, key="line_y")
        viz_config['color'] = st.sidebar.selectbox("Group by (optional)", [None] + categorical_cols, key="line_color")

    # --- Generate Chart Button ---
    if st.sidebar.button("📊 Generate Chart", type="primary", key="generate_viz"):
        if not all_cols:
            st.error("Cannot generate chart, no columns found in dataset.")
        else:
            with st.spinner("🎨 Generating visualization..."):
                response = make_api_request('visualize', method='POST', data=viz_config)
                
                if response and response.get('success'):
                    chart_json = response.get('chart_data')
                    if chart_json:
                        fig = go.Figure(chart_json)
                        st.session_state.last_chart = fig
                        st.success("✅ Visualization generated successfully!")
                    else:
                        st.error("API returned success but no chart data.")
                        st.session_state.last_chart = None
                else:
                    # Error is already displayed by make_api_request
                    st.session_state.last_chart = None
    
    # --- Display Chart ---
    st.markdown("---")
    if 'last_chart' in st.session_state and st.session_state.last_chart:
        st.plotly_chart(st.session_state.last_chart, use_container_width=True)
    else:
        st.info("🎨 Configure your chart in the sidebar and click 'Generate Chart' to see a visualization.")

data_visualization_page()