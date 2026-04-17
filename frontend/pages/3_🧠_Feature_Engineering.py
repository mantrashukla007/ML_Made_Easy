import streamlit as st
import pandas as pd
import numpy as np
import requests
import io
import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from api_client import make_api_request

def feature_engineering_page():
    """Feature engineering page"""
    st.title("🧠 Feature Engineering")
    
    if st.session_state.dataset is None:
        st.warning("⚠️ Please upload a dataset first!")
        return
    
    df = st.session_state.dataset
    
    tab1, tab2, tab3 = st.tabs(["🔤 Encoding", "⚖️ Scaling", "🎯 Selection"])

    with tab1:
        st.subheader("Feature Encoding")
        categorical_cols = df.select_dtypes(include=['object', 'category']).columns.tolist()
        
        if categorical_cols:
            st.write("Select categorical columns to encode. The remaining categorical columns will not be changed.")
            
            col1, col2 = st.columns(2)
            with col1:
                st.write("**One-Hot Encoding**")
                onehot_cols = st.multiselect("Select columns for one-hot encoding:", categorical_cols, key="ohe_cols")
            
            with col2:
                st.write("**Label Encoding**")
                label_cols = st.multiselect("Select columns for label encoding:", 
                                          [col for col in categorical_cols if col not in onehot_cols], key="le_cols")
            
            if st.button("Apply Encoding", type="primary", key="apply_encoding"):
                encoding_config = {}
                for col in onehot_cols:
                    encoding_config[col] = 'onehot'
                for col in label_cols:
                    encoding_config[col] = 'label'
                
                if not encoding_config:
                    st.warning("Please select columns to encode.")
                else:
                    with st.spinner("Applying encoding..."):
                        result = make_api_request('feature/encode', method='POST', data=encoding_config)
                        if result and result.get('success'):
                            encoded_df = pd.read_json(io.StringIO(result['encoded_data']), orient='split')
                            st.session_state.dataset = encoded_df
                            st.success(f"✅ Encoding applied successfully! New shape: {encoded_df.shape}")
                            st.rerun()
        else:
            st.info("No categorical columns found for encoding.")

    with tab2:
        st.subheader("Feature Scaling")
        numeric_cols = df.select_dtypes(include=np.number).columns.tolist()
        
        if numeric_cols:
            scaling_method = st.selectbox("Select scaling method:", 
                                        ["None", "StandardScaler", "MinMaxScaler"], key="scaling_method")
            
            if scaling_method != "None":
                scale_cols = st.multiselect("Select columns to scale:", numeric_cols, default=numeric_cols, key="scale_cols")
                
                if st.button("Apply Scaling", type="primary", key="apply_scaling"):
                    if not scale_cols:
                        st.warning("Please select columns to scale.")
                    else:
                        scaling_config = {}
                        for col in scale_cols:
                            if scaling_method == "StandardScaler":
                                scaling_config[col] = 'standard'
                            elif scaling_method == "MinMaxScaler":
                                scaling_config[col] = 'minmax'

                        with st.spinner("Applying scaling..."):
                            result = make_api_request('feature/scale', method='POST', data=scaling_config)
                            if result and result.get('success'):
                                scaled_df = pd.read_json(io.StringIO(result['scaled_data']), orient='split')
                                st.session_state.dataset = scaled_df
                                st.success("✅ Scaling applied successfully!")
                                st.rerun()
        else:
            st.info("No numeric columns found for scaling.")

    with tab3:
        st.subheader("Feature Selection")
        numeric_cols = df.select_dtypes(include=np.number).columns.tolist()
        if len(numeric_cols) > 1:
            if 'selected_features_for_application' not in st.session_state:
                st.session_state.selected_features_for_application = None

            target_col = st.selectbox("Select target column for analysis:", df.columns.tolist(), key="fs_target")
            
            if target_col:
                feature_cols = [col for col in numeric_cols if col != target_col]
                
                if feature_cols:
                    selection_method = st.selectbox("Selection method:", 
                                                  ["Correlation", "SelectKBest"], key="fs_method")
                    
                    if selection_method == "Correlation":
                        corr_threshold = st.slider("Correlation threshold with target:", 0.0, 1.0, 0.1, 0.05, key="fs_corr_thresh")
                    elif selection_method == "SelectKBest":
                        k_features = st.slider("Number of features to select:", 1, len(feature_cols), 
                                             min(5, len(feature_cols)), key="fs_k")
                    
                    col1, col2 = st.columns([1, 2])
                    with col1:
                        if st.button("Analyze Features", key="analyze_features"):
                            analysis_config = {
                                'target_column': target_col,
                                'method': 'correlation' if selection_method == "Correlation" else 'select_k_best'
                            }
                            if selection_method == "Correlation":
                                analysis_config['threshold'] = corr_threshold
                            elif selection_method == "SelectKBest":
                                analysis_config['k'] = k_features
                            
                            with st.spinner("Analyzing features..."):
                                result = make_api_request('feature/analyze', method='POST', data=analysis_config)
                                if result and result.get('success'):
                                    st.session_state.analysis_results = result['results']
                                else:
                                    st.session_state.analysis_results = None
                    
                    with col2:
                        if st.session_state.get('analysis_results'):
                            analysis_results = st.session_state.analysis_results
                            scores = analysis_results.get('scores', {})
                            selected_features = analysis_results.get('selected_features', [])
                            st.session_state.selected_features_for_application = selected_features

                            st.success(f"**Found {len(selected_features)} relevant features:**")
                            st.info(', '.join(selected_features))

                            if st.button("Apply Feature Selection", type="primary", key="apply_fs"):
                                features_to_keep = st.session_state.selected_features_for_application
                                if target_col not in features_to_keep:
                                    features_to_keep.append(target_col)
                                
                                with st.spinner("Applying feature selection..."):
                                    result = make_api_request('feature/select', method='POST', data={'features': features_to_keep})
                                    if result and result.get('success'):
                                        selected_df = pd.read_json(io.StringIO(result['selected_data']), orient='split')
                                        st.session_state.dataset = selected_df
                                        st.session_state.selected_features_for_application = None
                                        st.session_state.analysis_results = None
                                        st.success(f"✅ Feature selection applied! New shape: {selected_df.shape}")
                                        st.rerun()

                    if st.session_state.get('analysis_results'):
                        with st.expander("View Analysis Scores"):
                            analysis_results = st.session_state.analysis_results
                            scores = analysis_results.get('scores', {})
                            if selection_method == "Correlation":
                                st.write("**Feature Correlations with Target:**")
                                corr_df = pd.DataFrame.from_dict(scores, orient='index', columns=['Correlation']).sort_values('Correlation', ascending=False)
                                st.dataframe(corr_df.style.format('{:.3f}'), use_container_width=True)
                            elif selection_method == "SelectKBest":
                                st.write("**Feature Scores (SelectKBest):**")
                                feature_scores = pd.DataFrame.from_dict(scores, orient='index', columns=['Score']).sort_values('Score', ascending=False)
                                st.dataframe(feature_scores.style.format('{:.3f}'), use_container_width=True)
                                    
    st.markdown("---")
    st.subheader("Current Dataset Preview")
    st.dataframe(df.head(), use_container_width=True)

feature_engineering_page()
