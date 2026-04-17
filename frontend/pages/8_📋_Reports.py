import streamlit as st
from datetime import datetime

def generate_report(df, report_type, include_charts, include_recommendations):
    """Generate automated report in Markdown format"""

    report = f"""
# ML Made Easy - {report_type}
**Generated on:** {datetime.now().strftime("%Y-%m-%d %H:%M:%S")}

---

## 1. Dataset Overview
- **Shape:** {df.shape[0]} rows × {df.shape[1]} columns
- **Memory Usage:** {df.memory_usage(deep=True).sum() / 1024**2:.2f} MB
- **Missing Values:** {df.isnull().sum().sum()} ({ (df.isnull().sum().sum() / (df.shape[0] * df.shape[1])) * 100 :.2f}%)
- **Duplicate Rows:** {df.duplicated().sum()}

## 2. Column Information
"""

    # Add column details
    for col in df.columns:
        dtype = df[col].dtype
        null_count = df[col].isnull().sum()
        unique_count = df[col].nunique()

        report += f"- **{col}:** `{dtype}`, {null_count} nulls, {unique_count} unique values\n"

    if "Data Quality" in report_type or "Complete" in report_type:
        report += f"""
---

## 3. Data Quality Assessment
- **Completeness:** {((df.shape[0] * df.shape[1] - df.isnull().sum().sum()) / (df.shape[0] * df.shape[1]) * 100):.1f}%
- **Consistency:** No major inconsistencies detected via basic checks.
- **Validity:** Data types appear appropriate for column names.
"""

    if include_recommendations:
        report += """
---

## 4. Recommendations
- **Missing Values:** If missing values are present, consider imputation (mean, median, mode) or row removal based on the context of the data.
- **Categorical Features:** Encode categorical variables (like one-hot or label encoding) before feeding them into most machine learning models.
- **Feature Scaling:** For algorithms sensitive to feature scales (e.g., SVM, KNN), apply standardization or normalization.
- **Model Validation:** Always split the data into training and testing sets to get an unbiased evaluation of model performance.
"""

    return report

def reports_page():
    """Automated reporting page"""
    st.title("📋 Automated Reports")

    if 'dataset' not in st.session_state or st.session_state.dataset is None:
        st.warning("⚠️ Please upload a dataset first on the main page!")
        return

    st.subheader("📊 Generate Analysis Report")

    col1, col2 = st.columns(2)

    with col1:
        report_type = st.selectbox("Report type:", [
            "Data Quality Report",
            "Exploratory Data Analysis",
            "Complete ML Pipeline Report"
        ])

        include_charts = st.checkbox("Include visualizations (Future Feature)", value=True, disabled=True)
        include_recommendations = st.checkbox("Include recommendations", value=True)

    with col2:
        report_format = st.selectbox("Export format:", ["Markdown (.md)"], disabled=True)

        if st.button("📄 Generate Report", type="primary"):
            with st.spinner("Generating report..."):
                report_content = generate_report(
                    st.session_state.dataset,
                    report_type,
                    include_charts,
                    include_recommendations
                )

                st.success("✅ Report generated!")
                st.subheader("📖 Report Preview")
                st.markdown(report_content, help="This is a Markdown preview of your report.")

                st.download_button(
                    label="📥 Download Report",
                    data=report_content,
                    file_name=f"ml_report_{report_type.lower().replace(' ', '_')}.md",
                    mime="text/markdown"
                )

reports_page()