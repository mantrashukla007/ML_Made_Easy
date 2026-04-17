import streamlit as st
import pandas as pd
import base64
import plotly.express as px
import sys
import os

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from api_client import make_api_request

def model_deployment_page():
    """Model deployment page"""
    st.title("🚀 Model Deployment")

    # Check if models are trained
    if not st.session_state.get('trained_models'):
        st.warning("⚠️ Please train some models first on the 'Model Training' page!")
        return

    model_names = st.session_state.trained_models
    selected_model = st.selectbox("Select a trained model to deploy:", model_names)

    tab1, tab2, tab3 = st.tabs(["🔮 Real-time Prediction", "📦 Export Model", "📝 Generate API"])

    with tab1:
        st.subheader("Real-time Prediction")

        if not st.session_state.get('feature_names'):
            st.warning("Feature names not found. Please re-train a model to enable predictions.")
            return

        st.write(f"**Enter feature values to predict with `{selected_model}`:**")

        with st.form(key='prediction_form'):
            input_data = {}
            # Use 3 columns for a cleaner layout
            cols = st.columns(3)

            feature_names = st.session_state.feature_names
            df = st.session_state.dataset

            for i, feature in enumerate(feature_names):
                with cols[i % 3]:
                    # Use original dataset to infer input type and default values
                    if feature in df.columns:
                        col_data = df[feature]
                        if pd.api.types.is_numeric_dtype(col_data):
                            input_data[feature] = st.number_input(
                                f"{feature}",
                                value=float(col_data.mean()),
                                key=f"predict_input_{feature}"
                            )
                        else:
                            # For categorical, use a selectbox with unique values
                            unique_vals = col_data.unique().tolist()
                            input_data[feature] = st.selectbox(
                                f"{feature}",
                                unique_vals,
                                key=f"predict_input_{feature}"
                            )
                    else:
                        # For features created during encoding (e.g., one-hot)
                        input_data[feature] = st.number_input(
                            f"{feature}",
                            value=0.0,
                            key=f"predict_input_{feature}",
                            help="This feature was likely generated during encoding."
                        )

            submitted = st.form_submit_button("🎯 Make Prediction")

        if submitted:
            with st.spinner("Sending data to backend for prediction..."):
                payload = {
                    'model_name': selected_model,
                    'input_data': input_data
                }
                response = make_api_request('predict', method='POST', data=payload)

                if response and response.get('success'):
                    prediction = response['prediction'][0]

                    if 'probabilities' in response:
                        st.success(f"**Predicted Class:** `{prediction}`")

                        probabilities = response['probabilities'][0]
                        class_labels = response.get('class_labels', [f"Class {i}" for i in range(len(probabilities))])

                        prob_df = pd.DataFrame({
                            'Class': class_labels,
                            'Probability': probabilities
                        }).sort_values('Probability', ascending=False)

                        st.write("**Prediction Probabilities:**")
                        st.dataframe(prob_df.style.format({'Probability': '{:.2%}'}), use_container_width=True)

                        fig = px.bar(prob_df, x='Class', y='Probability',
                                   title='Prediction Probabilities',
                                   color='Class', text_auto='.2%')
                        st.plotly_chart(fig, use_container_width=True)
                    else:
                        # Regression case
                        st.success(f"**Prediction:** `{prediction:,.4f}`")
                # Error is handled by make_api_request

    with tab2:
        st.subheader("Export Model")
        export_format = st.selectbox("Export format:", ["Joblib (.joblib)", "Pickle (.pkl)"])

        if st.button("💾 Export & Download Model", type="primary"):
            with st.spinner("Preparing model for download..."):
                payload = {
                    'model_name': selected_model,
                    'format': 'joblib' if export_format == "Joblib (.joblib)" else 'pickle'
                }
                response = make_api_request('export/model', method='POST', data=payload)

                if response and response.get('success'):
                    st.success(f"✅ {response['message']}")
                    st.session_state.exported_filename = response['filename']

                    file_content_b64 = response['file_content']
                    file_content_bytes = base64.b64decode(file_content_b64)

                    st.download_button(
                        label=f"📥 Download {response['filename']}",
                        data=file_content_bytes,
                        file_name=response['filename'],
                        mime="application/octet-stream"
                    )
                    # No rerun needed, just provide the download
                # Error is handled by make_api_request

    with tab3:
        st.subheader("Generate Prediction API Code")
        exported_filename = st.session_state.get('exported_filename', f"{selected_model}_model.joblib")
        st.info(f"API code will be based on a model file named: **{exported_filename}**")

        api_code = f'''
from flask import Flask, request, jsonify
import joblib
import pandas as pd

app = Flask(__name__)

# Load the trained model
# Make sure '{exported_filename}' is in the same directory as this script.
try:
    model = joblib.load('{exported_filename}')
    print("✅ Model loaded successfully.")
except FileNotFoundError:
    print("❌ Model file not found. Please ensure '{exported_filename}' is in the correct path.")
    model = None

@app.route('/predict', methods=['POST'])
def predict():
    if model is None:
        return jsonify({{'error': 'Model is not loaded.'}}), 500

    try:
        # Get input data from JSON request
        data = request.json

        # Convert to DataFrame
        # The order of features in `data` must match the training order.
        df = pd.DataFrame([data])

        # Make prediction
        prediction = model.predict(df)

        # Prepare response
        response = {{'prediction': prediction.tolist()}}

        if hasattr(model, 'predict_proba'):
            probabilities = model.predict_proba(df)
            response['probabilities'] = probabilities.tolist()

        return jsonify(response)

    except Exception as e:
        return jsonify({{'error': str(e)}}), 400

@app.route('/health', methods=['GET'])
def health():
    return jsonify({{'status': 'healthy' if model else 'unhealthy: model not loaded'}})

if __name__ == '__main__':
    # Example: python api_server.py
    app.run(debug=True, host='0.0.0.0', port=5001)
'''
        st.code(api_code, language='python')

        api_filename = "api_server.py"
        st.download_button(
            label=f"📥 Download {api_filename}",
            data=api_code,
            file_name=api_filename,
            mime="text/plain"
        )

model_deployment_page()