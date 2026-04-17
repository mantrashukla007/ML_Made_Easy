import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import sys
import os

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from api_client import make_api_request
def model_training_page():
    """Model training page"""
    st.title("🤖 Model Training & Evaluation")
    
    if 'dataset' not in st.session_state or st.session_state.dataset is None:
        st.warning("⚠️ Please upload a dataset first on the main page!")
        return
    
    df = st.session_state.dataset
    
    # Target selection
    st.subheader("🎯 Target Variable Selection")
    
    col1, col2 = st.columns(2)
    
    with col1:
        target_column = st.selectbox("Select target column:", df.columns.tolist())
        
        if target_column:
            # Determine problem type
            if df[target_column].dtype == 'object' or df[target_column].nunique() < 20:
                problem_type = "Classification"
                st.success(f"✅ Detected: **{problem_type}** problem")
                st.info(f"Target has {df[target_column].nunique()} unique classes")
            else:
                problem_type = "Regression"
                st.success(f"✅ Detected: **{problem_type}** problem")
                st.info(f"Target range: {df[target_column].min():.2f} to {df[target_column].max():.2f}")
    
    with col2:
        if target_column:
            # Target distribution
            if problem_type == "Classification":
                value_counts = df[target_column].value_counts()
                fig = px.bar(x=value_counts.index, y=value_counts.values,
                           title=f"Target Distribution: {target_column}")
                fig.update_xaxes(title=target_column)
                fig.update_yaxes(title="Count")
            else:
                fig = px.histogram(df, x=target_column, 
                                 title=f"Target Distribution: {target_column}")
            
            st.plotly_chart(fig, use_container_width=True)
    
    if not target_column:
        return
    
    # Model selection
    st.subheader("🔧 Model Configuration")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.write("**Algorithm Selection:**")
        
        if problem_type == "Classification":
            available_models = {
                'logistic_regression': 'Logistic Regression',
                'random_forest': 'Random Forest',
                'decision_tree': 'Decision Tree',
                'svm': 'Support Vector Machine',
                'knn': 'K-Nearest Neighbors',
                'xgboost': 'XGBoost'
            }
        else:
            available_models = {
                'random_forest_reg': 'Random Forest',
                'decision_tree_reg': 'Decision Tree',
                'svm_reg': 'Support Vector Machine',
                'knn_reg': 'K-Nearest Neighbors'
            }
        
        selected_models = []
        for model_key, model_name in available_models.items():
            if st.checkbox(model_name, value=True):
                selected_models.append(model_key)
        
        st.write("**Training Options:**")
        test_size = st.slider("Test set size:", 0.1, 0.5, 0.2, 0.05)
        use_grid_search = st.checkbox("Use hyperparameter tuning", value=True)
        
        if st.checkbox("Advanced Options"):
            random_state = st.number_input("Random state:", value=42)
            cross_validation = st.checkbox("Cross-validation", value=True)
    
    with col2:
        st.write("**Feature Information:**")
        
        # Feature preparation preview
        feature_cols = [col for col in df.columns if col != target_column]
        numeric_features = df[feature_cols].select_dtypes(include=[np.number]).columns.tolist()
        categorical_features = df[feature_cols].select_dtypes(include=['object']).columns.tolist()
        
        st.write(f"**Total features:** {len(feature_cols)}")
        st.write(f"**Numeric features:** {len(numeric_features)}")
        st.write(f"**Categorical features:** {len(categorical_features)}")
        
        if categorical_features:
            st.warning(f"⚠️ {len(categorical_features)} categorical features found. Please encode them using the 'Feature Engineering' page before training.")
            with st.expander("View categorical features"):
                st.write(categorical_features)
    
    # Train models
    if st.button("🚀 Train Models", type="primary"):
        if not selected_models:
            st.error("Please select at least one model!")
            return
        
        train_config = {
            'target_column': target_column,
            'model_types': selected_models,
            'test_size': test_size,
            'use_grid_search': use_grid_search
        }

        with st.spinner("🚀 Calling backend to train models... This may take a few minutes."):
            response = make_api_request('train', method='POST', data=train_config)

            if response and response.get('success'):
                st.success("✅ Model training completed successfully by the backend!")

                # The backend now holds the trained models.
                # We store the results and names of trained models in the session.
                st.session_state.model_results = response.get('results', {})
                st.session_state.trained_models = response.get('trained_models', [])
                st.session_state.best_model_name = response.get('best_model')
                st.session_state.problem_type = problem_type
                st.session_state.target_column = response.get('target_column')
                st.session_state.feature_names = response.get('feature_names', [])
                st.session_state.experiment_id = response.get('experiment_id')
                
                # Update history
                history_resp = make_api_request('experiments', method='GET')
                if history_resp and history_resp.get('success'):
                    st.session_state.experiment_history = history_resp['experiments']
                
                # Rerun to update the display with results
                st.rerun()
            else:
                # Error is handled by make_api_request
                pass
    
    # Display results
    if hasattr(st.session_state, 'model_results') and st.session_state.model_results:
        st.subheader("📊 Model Performance")
        
        results = st.session_state.model_results
        problem_type = st.session_state.problem_type
        
        # Create metrics comparison
        metrics_data = []
        for model_name, result in results.items():
            row = {'Model': model_name.replace('_', ' ').title()}
            row.update(result)
            metrics_data.append(row)
        
        metrics_df = pd.DataFrame(metrics_data)
        
        # Display metrics table
        st.dataframe(metrics_df.round(4), use_container_width=True)
        
        # Best model identification
        if st.session_state.get('best_model_name'):
            best_model_name = st.session_state.best_model_name.replace('_', ' ').title()
            st.success(f"🏆 Best Model (according to backend): **{best_model_name}**")
        
        # Visualize model comparison
        col1, col2 = st.columns(2)
        
        with col1:
            if problem_type == "Classification":
                fig = px.bar(metrics_df, x='Model', y='accuracy', 
                           title='Model Accuracy Comparison')
            else:
                fig = px.bar(metrics_df, x='Model', y='r2_score', 
                           title='Model R² Score Comparison')
            
            fig.update_xaxes(tickangle=45)
            st.plotly_chart(fig, use_container_width=True)
        
        with col2:
            if problem_type == "Classification":
                fig = px.bar(metrics_df, x='Model', y='f1_score', 
                           title='Model F1-Score Comparison')
            else:
                fig = px.bar(metrics_df, x='Model', y='rmse', 
                           title='Model RMSE Comparison')
            
            fig.update_xaxes(tickangle=45)
            st.plotly_chart(fig, use_container_width=True)
        
        # Feature importance (for models that support it)
        st.subheader("🎯 Feature Importance")
        
        if st.session_state.get('trained_models'):
            model_names = st.session_state.trained_models
            selected_model_for_importance = st.selectbox(
                "Select a trained model to view feature importance:", 
                model_names,
                key="fi_model_select"
            )
            
            if st.button("📊 Generate Feature Importance Plot", key="generate_fi_plot"):
                if not selected_model_for_importance:
                    st.warning("Please select a model first.")
                    return
                
                with st.spinner(f"Calculating feature importance for {selected_model_for_importance}..."):
                    payload = {
                        'model_name': selected_model_for_importance, 
                        'experiment_id': getattr(st.session_state, 'experiment_id', None)
                    }
                    response = make_api_request('feature_importance', method='POST', data=payload)
                    
                    if response and response.get('success'):
                        feature_importance_data = response.get('feature_importance')
                        
                        if feature_importance_data:
                            fi_df = pd.DataFrame(feature_importance_data)
                            
                            if not fi_df.empty:
                                # Sort for better visualization
                                fi_df = fi_df.sort_values('importance', ascending=True)
                                
                                fig = px.bar(fi_df, 
                                             x='importance', 
                                             y='feature', 
                                             orientation='h',
                                             title=f'Feature Importance for {selected_model_for_importance.replace("_", " ").title()}',
                                             labels={'importance': 'Importance Score', 'feature': 'Feature'})
                                fig.update_layout(showlegend=False)
                                st.plotly_chart(fig, use_container_width=True)
                            else:
                                st.info(f"No feature importance data available for {selected_model_for_importance}. This model type might not support direct feature importance extraction (e.g., KNN, SVM without linear kernel).")
                        else:
                            st.info(f"No feature importance data available for {selected_model_for_importance}.")
                    else:
                        # Error message is already displayed by make_api_request
                        pass
        else:
            st.info("Train models first to view feature importance.")

        st.markdown("---")
        st.header("🕰️ Model History & Registry")
        col1, col2 = st.columns([3, 1])
        with col2:
            if st.button("🔄 Refresh History"):
                history_resp = make_api_request('experiments', method='GET')
                if history_resp and history_resp.get('success'):
                    st.session_state.experiment_history = history_resp['experiments']
                st.rerun()
                
        if hasattr(st.session_state, 'experiment_history') and st.session_state.experiment_history:
            exp_df = []
            for exp in st.session_state.experiment_history:
                for m_name, metrics in exp['metrics'].items():
                    row = {
                        'Experiment ID': exp['id'],
                        'Timestamp': exp['timestamp'],
                        'Target': exp['target_column'],
                        'Model': m_name,
                        'Best in Set': "🏆 Yes" if exp['best_model'] == m_name else "No"
                    }
                    if 'accuracy' in metrics:
                        row['Accuracy'] = metrics['accuracy']
                        row['F1'] = metrics['f1_score']
                    elif 'r2_score' in metrics:
                        row['R2'] = metrics['r2_score']
                        row['RMSE'] = metrics['rmse']
                    
                    exp_df.append(row)
            
            history_df = pd.DataFrame(exp_df)
            history_df['Timestamp'] = pd.to_datetime(history_df['Timestamp']).dt.strftime('%Y-%m-%d %H:%M:%S')
            st.dataframe(history_df.sort_values(by='Timestamp', ascending=False), use_container_width=True)
        else:
            st.info("No prior experiments found.")

        st.info(
            "ℹ️ Detailed prediction analysis (e.g., confusion matrix, residuals plots) "
            "require the trained model objects, which now reside on the backend. "
            "These features will be available on the 'Model Evaluation' page in a future update, "
            "which will communicate with the backend to get the required data."
        )

model_training_page()
