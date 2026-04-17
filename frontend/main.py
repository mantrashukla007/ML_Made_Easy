

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import io
import sys
import os
import hashlib

# Add pages directory to path
sys.path.append(os.path.join(os.path.dirname(__file__), 'pages'))

# Import shared utility functions
from api_client import make_api_request

# Configure Streamlit page
st.set_page_config(
    page_title="ML Made Easy",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded"
)

# A more professional and clean dark theme for the application
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');
    
    html, body, [class*="st-"] {
        font-family: 'Inter', sans-serif;
    }

    .stApp {
        background-color: #0F1116;
    }

    .st-emotion-cache-1d391kg { /* Sidebar */
        background-color: #15171C;
        border-right: 1px solid #2D333B;
    }

    h1, h2, h3 {
        font-weight: 600;
    }

    .stButton > button {
        border-radius: 8px;
        font-weight: 600;
    }

    .st-emotion-cache-1y4p8pa { /* Main content area */
        padding-top: 2rem;
    }
</style>
""", unsafe_allow_html=True)

# Initialize session state
if 'dataset' not in st.session_state:
    st.session_state.dataset = None
if 'dataset_info' not in st.session_state:
    st.session_state.dataset_info = None
if 'trained_models' not in st.session_state:
    st.session_state.trained_models = {}
if 'last_uploaded_signature' not in st.session_state:
    st.session_state.last_uploaded_signature = None

def upload_data_page():
    """Data upload page"""
    st.title("📁 Upload & Manage Data")
    st.markdown("Upload your dataset to get started. Supported formats: `CSV`, `Excel`, `JSON`.")

    uploaded_file = st.file_uploader(
        "Choose a file", 
        type=['csv', 'xlsx', 'xls', 'json'],
        help="Supported formats: CSV, Excel, JSON"
    )
    
    if uploaded_file is not None:
        file_bytes = uploaded_file.getvalue()
        file_signature = (uploaded_file.name, hashlib.md5(file_bytes).hexdigest())

        if st.session_state.last_uploaded_signature != file_signature:
            # Upload to backend
            files = {'file': (uploaded_file.name, file_bytes, uploaded_file.type)}
            result = make_api_request('upload', method='POST', files=files)

            if result and result.get('success'):
                st.success("✅ File uploaded successfully!")
                st.session_state.last_uploaded_signature = file_signature

                # Store dataset info
                dataset_info = result['data']
                st.session_state.dataset_info = dataset_info

                # Load dataset for frontend use
                uploaded_file.seek(0)
                if uploaded_file.name.endswith('.csv'):
                    st.session_state.dataset = pd.read_csv(uploaded_file)
                elif uploaded_file.name.endswith(('.xlsx', '.xls')):
                    st.session_state.dataset = pd.read_excel(uploaded_file)
                elif uploaded_file.name.endswith('.json'):
                    st.session_state.dataset = pd.read_json(uploaded_file)

                st.rerun()

    if st.session_state.dataset is not None:
        st.markdown("---")
        st.subheader("📋 Dataset Information")
        
        info = st.session_state.dataset_info
        col1, col2 = st.columns(2)
        with col1:
            st.metric("Filename", info['filename'])
            st.metric("Rows", f"{info['shape'][0]:,}")
            st.metric("Columns", info['shape'][1])
        with col2:
            st.metric("Memory Usage", f"{info['memory_usage_mb']:.2f} MB")
            st.metric("Duplicate Rows", f"{info['duplicate_rows']:,}")

        st.subheader("👀 Dataset Preview")
        st.dataframe(st.session_state.dataset.head(10), use_container_width=True)

    st.markdown("---")
    st.subheader("📚 Or Use a Sample Dataset")
    col1, col2, col3 = st.columns(3)
    
    with col1:
        if st.button("🏠 Load Housing Dataset"):
            # Create sample housing dataset
            np.random.seed(42)
            n_samples = 1000
            data = {
                'bedrooms': np.random.randint(1, 6, n_samples),
                'bathrooms': np.random.randint(1, 4, n_samples),
                'sqft_living': np.random.randint(500, 5000, n_samples),
                'sqft_lot': np.random.randint(1000, 20000, n_samples),
                'floors': np.random.choice([1, 1.5, 2, 2.5, 3], n_samples),
                'waterfront': np.random.choice([0, 1], n_samples, p=[0.9, 0.1]),
                'condition': np.random.randint(1, 6, n_samples),
                'grade': np.random.randint(3, 13, n_samples),
                'yr_built': np.random.randint(1900, 2022, n_samples),
            }
            # Create price based on features with some noise
            price = (data['bedrooms'] * 50000 + 
                    data['bathrooms'] * 30000 + 
                    data['sqft_living'] * 150 + 
                    data['sqft_lot'] * 5 + 
                    data['waterfront'] * 200000 + 
                    data['condition'] * 20000 + 
                    data['grade'] * 25000 + 
                    np.random.normal(0, 50000, n_samples))
            data['price'] = np.maximum(price, 50000)  # Minimum price
            df = pd.DataFrame(data)
            # Upload to backend to sync state
            import io
            csv_buffer = io.StringIO()
            df.to_csv(csv_buffer, index=False)
            files = {'file': ('housing_sample.csv', csv_buffer.getvalue(), 'text/csv')}
            result = make_api_request('upload', method='POST', files=files)
            if result and result.get('success'):
                st.session_state.dataset_info = result['data']
                st.session_state.dataset = df
                st.success("✅ Housing dataset loaded!")
                st.rerun()
    with col2:
        if st.button("🌸 Load Iris Dataset"):
            from sklearn.datasets import load_iris
            iris = load_iris()
            iris_df = pd.DataFrame(iris.data, columns=iris.feature_names)
            iris_df['species'] = iris.target_names[iris.target]
            # Upload to backend to sync state
            import io
            csv_buffer = io.StringIO()
            iris_df.to_csv(csv_buffer, index=False)
            files = {'file': ('iris_sample.csv', csv_buffer.getvalue(), 'text/csv')}
            result = make_api_request('upload', method='POST', files=files)
            if result and result.get('success'):
                st.session_state.dataset_info = result['data']
                st.session_state.dataset = iris_df
                st.success("✅ Iris dataset loaded!")
                st.rerun()
    with col3:
        if st.button("🍷 Load Wine Dataset"):
            # Create sample wine dataset
            np.random.seed(42)
            n_samples = 800
            data = {
                'fixed_acidity': np.random.normal(8.3, 1.7, n_samples),
                'volatile_acidity': np.random.normal(0.5, 0.18, n_samples),
                'citric_acid': np.random.normal(0.27, 0.19, n_samples),
                'residual_sugar': np.random.exponential(2.5, n_samples),
                'chlorides': np.random.normal(0.087, 0.047, n_samples),
                'free_sulfur_dioxide': np.random.normal(15.9, 10.5, n_samples),
                'total_sulfur_dioxide': np.random.normal(46, 32.9, n_samples),
                'density': np.random.normal(0.996, 0.002, n_samples),
                'pH': np.random.normal(3.31, 0.15, n_samples),
                'sulphates': np.random.normal(0.66, 0.17, n_samples),
                'alcohol': np.random.normal(10.4, 1.07, n_samples),
            }
            # Create quality score based on features
            quality_score = (data['alcohol'] * 0.3 + 
                           (10 - data['volatile_acidity'] * 10) * 0.2 + 
                           data['citric_acid'] * 2 + 
                           np.random.normal(0, 0.5, n_samples))
            data['quality'] = np.clip(np.round(quality_score), 3, 9).astype(int)
            df = pd.DataFrame(data)
            # Upload to backend to sync state
            import io
            csv_buffer = io.StringIO()
            df.to_csv(csv_buffer, index=False)
            files = {'file': ('wine_sample.csv', csv_buffer.getvalue(), 'text/csv')}
            result = make_api_request('upload', method='POST', files=files)
            if result and result.get('success'):
                st.session_state.dataset_info = result['data']
                st.session_state.dataset = df
                st.success("✅ Sample wine dataset loaded!")
                st.rerun()

def sidebar_status():
    """Display dataset and model status in the sidebar."""
    with st.sidebar:
        st.title("🤖 ML Made Easy")
        st.markdown("---")

        if st.session_state.get('dataset') is not None:
            st.subheader("Current Dataset")
            st.metric("Rows", f"{st.session_state.dataset.shape[0]:,}")
            st.metric("Columns", st.session_state.dataset.shape[1])
            if st.button("🗑️ Clear Dataset"):
                for key in list(st.session_state.keys()):
                    del st.session_state[key]
                st.rerun()
            st.markdown("---")

        if st.session_state.get('trained_models'):
            st.subheader("Trained Models")
            st.metric("Models Ready", len(st.session_state.trained_models))
            st.markdown("---")

        st.info("© 2024 ML Made Easy")

def main():
    """Main application"""
    sidebar_status()
    upload_data_page()

if __name__ == "__main__":
    main()
