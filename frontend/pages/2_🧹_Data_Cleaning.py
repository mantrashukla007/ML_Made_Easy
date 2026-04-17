import streamlit as st
import pandas as pd
import io
import sys
import os

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from api_client import make_api_request

def data_cleaning_page():
    """Data cleaning page"""
    st.title("🧹 Data Cleaning")

    if 'dataset' not in st.session_state or st.session_state.dataset is None:
        st.warning("⚠️ Please upload a dataset first on the main page!")
        return

    df = st.session_state.dataset

    st.subheader("🛠️ Cleaning Options")

    with st.expander("Cleaning Configuration", expanded=True):
        col1, col2 = st.columns(2)

        with col1:
            st.write("**Missing Values**")
            handle_missing = st.checkbox("Handle missing values", value=True)

            if handle_missing:
                numeric_strategy = st.selectbox("Numeric columns strategy:",
                                              ["median", "mean", "knn", "drop"])
                categorical_strategy = st.selectbox("Categorical columns strategy:",
                                                  ["mode", "drop"])
            else:
                numeric_strategy, categorical_strategy = None, None

            st.write("**Duplicates**")
            remove_duplicates = st.checkbox("Remove duplicate rows", value=True)

        with col2:
            st.write("**Outliers**")
            handle_outliers = st.checkbox("Handle outliers (for numeric columns)")
            if handle_outliers:
                outlier_method = st.selectbox("Outlier handling method:",
                                            ["clip", "remove"], help="Clip replaces outliers with a threshold value. Remove deletes rows with outliers.")
            else:
                outlier_method = None

            st.write("**Column Removal**")
            null_threshold = st.slider("Remove columns with missing value % >",
                                     0.0, 1.0, 0.9, 0.05)

            # Show columns that would be removed
            null_percentages = df.isnull().sum() / len(df)
            cols_to_remove = null_percentages[null_percentages > null_threshold].index.tolist()

            if cols_to_remove:
                st.warning(f"Columns to be removed: {', '.join(cols_to_remove)}")
            else:
                st.info("No columns exceed the removal threshold.")

    cleaning_options = {
        'handle_missing': handle_missing,
        'numeric_strategy': numeric_strategy,
        'categorical_strategy': categorical_strategy,
        'remove_duplicates': remove_duplicates,
        'handle_outliers': handle_outliers,
        'outlier_method': outlier_method,
        'null_threshold': null_threshold
    }

    # Action buttons
    col1, col2 = st.columns(2)
    with col1:
        if st.button("🔍 Preview Cleaning Effects"):
            with st.spinner("Generating preview..."):
                result = make_api_request('dataset/clean/preview', method='POST', data=cleaning_options)

                if result and result.get('success'):
                    st.write("#### Before Cleaning:")
                    st.metric("Shape", f"{df.shape[0]}x{df.shape[1]}")
                    st.metric("Missing values", f"{df.isnull().sum().sum():,}")
                    st.metric("Duplicates", f"{df.duplicated().sum():,}")

                    st.write("#### After Cleaning (Preview):")
                    st.metric("Shape", f"{result['new_shape'][0]}x{result['new_shape'][1]}")
                    st.metric("Missing values", f"{result['missing_values']:,}")
                    st.metric("Duplicates", f"{result['duplicates']:,}")
                else:
                    st.error(f"Preview failed: {result.get('error', 'Unknown error') if result else 'No response'}")

    with col2:
        if st.button("✨ Apply Cleaning", type="primary"):
            with st.spinner("Applying cleaning operations..."):
                result = make_api_request('dataset/clean', method='POST', data=cleaning_options)

                if result and result.get('success'):
                    # Reconstruct the DataFrame from the JSON string returned by the API
                    cleaned_data_json = result['cleaned_data']
                    cleaned_df = pd.read_json(io.StringIO(cleaned_data_json), orient='split')
                    original_shape = st.session_state.dataset.shape
                    st.session_state.dataset = cleaned_df

                    st.success("✅ Data cleaning completed!")
                    st.info(f"Dataset shape changed from {original_shape} to {cleaned_df.shape}")
                    st.rerun()
                else:
                    st.error(f"Cleaning failed: {result.get('error', 'Unknown error') if result else 'No response'}")

    st.markdown("---")
    st.subheader("Current Dataset Preview")
    st.dataframe(df.head(), use_container_width=True)

data_cleaning_page()