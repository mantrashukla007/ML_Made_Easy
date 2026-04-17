import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots

def data_exploration_page():
    """Data exploration page"""
    st.title("🔍 Data Exploration")

    if 'dataset' not in st.session_state or st.session_state.dataset is None:
        st.warning("⚠️ Please upload a dataset first on the main page!")
        return

    df = st.session_state.dataset

    # Dataset overview
    st.markdown("### Dataset Overview")
    col1, col2, col3, col4 = st.columns(4)

    with col1:
        st.metric("Total Rows", f"{df.shape[0]:,}")
    with col2:
        st.metric("Total Columns", df.shape[1])
    with col3:
        st.metric("Missing Values", f"{df.isnull().sum().sum():,}")
    with col4:
        st.metric("Duplicate Rows", f"{df.duplicated().sum():,}")

    # Detailed statistics
    tab1, tab2, tab3, tab4 = st.tabs(["📊 Statistics", "❓ Missing Data", "📈 Distributions", "🔗 Correlations"])

    with tab1:
        st.subheader("Descriptive Statistics")

        # Numeric columns
        numeric_cols = df.select_dtypes(include=np.number).columns
        if not numeric_cols.empty:
            st.write("**Numeric Columns:**")
            st.dataframe(df[numeric_cols].describe().round(2), use_container_width=True)

        # Categorical columns
        categorical_cols = df.select_dtypes(include=['object', 'category']).columns
        if not categorical_cols.empty:
            st.write("**Categorical Columns:**")
            st.dataframe(df[categorical_cols].describe(), use_container_width=True)

    with tab2:
        st.subheader("Missing Data Analysis")

        missing_data = df.isnull().sum()
        missing_data = missing_data[missing_data > 0].sort_values(ascending=False)

        if not missing_data.empty:
            missing_df = pd.DataFrame({
                'Column': missing_data.index,
                'Missing Count': missing_data.values,
                'Missing Percentage': (missing_data.values / len(df) * 100)
            })

            st.dataframe(missing_df.style.format({'Missing Percentage': '{:.2f}%'}), use_container_width=True)

            # Missing data visualization
            fig = px.bar(missing_df, x='Column', y='Missing Percentage',
                         title='Percentage of Missing Data by Column', text_auto='.2f%')
            fig.update_layout(xaxis_tickangle=-45)
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.success("✅ No missing data found!")

    with tab3:
        st.subheader("Data Distributions")
        numeric_cols = df.select_dtypes(include=np.number).columns
        if not numeric_cols.empty:
            selected_col = st.selectbox("Select a numeric column to visualize its distribution:", numeric_cols)
            if selected_col:
                fig = px.histogram(df, x=selected_col, marginal="box",
                                 title=f"Distribution of {selected_col}")
                st.plotly_chart(fig, use_container_width=True)
        else:
            st.info("No numeric columns available for distribution plots.")

    with tab4:
        st.subheader("Correlation Analysis")
        numeric_cols = df.select_dtypes(include=np.number).columns
        if len(numeric_cols) > 1:
            corr_matrix = df[numeric_cols].corr()

            fig = go.Figure(data=go.Heatmap(
                z=corr_matrix.values,
                x=corr_matrix.columns,
                y=corr_matrix.columns,
                colorscale='RdBu_r',
                zmin=-1,
                zmax=1
            ))
            fig.update_layout(title='Correlation Matrix of Numeric Columns')
            st.plotly_chart(fig, use_container_width=True)

            # High correlations
            st.write("**Highly Correlated Pairs (|r| > 0.8)**")
            high_corr = corr_matrix.unstack().sort_values(ascending=False).drop_duplicates()
            high_corr = high_corr[high_corr != 1]
            high_corr = high_corr[abs(high_corr) > 0.8]

            if not high_corr.empty:
                st.dataframe(high_corr.to_frame(name="Correlation").style.format({'Correlation': '{:.3f}'}), use_container_width=True)
            else:
                st.info("No pairs with correlation > 0.8 found.")
        else:
            st.info("Not enough numeric columns to calculate correlation.")

data_exploration_page()