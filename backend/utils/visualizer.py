import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import json
import base64
from io import BytesIO

class Visualizer:
    def __init__(self):
        self.color_palette = px.colors.qualitative.Set3
        
    def suggest_chart_type(self, df, x_col=None, y_col=None):
        """Suggest appropriate chart types based on data types"""
        suggestions = []
        
        if x_col and y_col:
            x_type = 'numeric' if pd.api.types.is_numeric_dtype(df[x_col]) else 'categorical'
            y_type = 'numeric' if pd.api.types.is_numeric_dtype(df[y_col]) else 'categorical'
            
            if x_type == 'numeric' and y_type == 'numeric':
                suggestions = ['scatter', 'line', 'heatmap']
            elif x_type == 'categorical' and y_type == 'numeric':
                suggestions = ['bar', 'box', 'violin']
            elif x_type == 'categorical' and y_type == 'categorical':
                suggestions = ['bar', 'heatmap', 'sunburst']
            else:
                suggestions = ['bar', 'scatter']
        elif x_col:
            if pd.api.types.is_numeric_dtype(df[x_col]):
                suggestions = ['histogram', 'box', 'violin']
            else:
                suggestions = ['bar', 'pie']
        
        return suggestions
    
    def create_chart(self, df, config):
        """Create chart based on configuration"""
        chart_type = config.get('chart_type')
        x_col = config.get('x_column')
        y_col = config.get('y_column')
        color_col = config.get('color_column')
        title = config.get('title', f'{chart_type.title()} Chart')
        
        try:
            if chart_type == 'scatter':
                fig = px.scatter(df, x=x_col, y=y_col, color=color_col, title=title)
                
            elif chart_type == 'line':
                fig = px.line(df, x=x_col, y=y_col, color=color_col, title=title)
                
            elif chart_type == 'bar':
                if y_col:
                    fig = px.bar(df, x=x_col, y=y_col, color=color_col, title=title)
                else:
                    value_counts = df[x_col].value_counts()
                    fig = px.bar(x=value_counts.index, y=value_counts.values, title=title)
                    
            elif chart_type == 'histogram':
                fig = px.histogram(df, x=x_col, color=color_col, title=title)
                
            elif chart_type == 'box':
                fig = px.box(df, x=x_col, y=y_col, color=color_col, title=title)
                
            elif chart_type == 'violin':
                fig = px.violin(df, x=x_col, y=y_col, color=color_col, title=title)
                
            elif chart_type == 'pie':
                value_counts = df[x_col].value_counts()
                fig = px.pie(values=value_counts.values, names=value_counts.index, title=title)
                
            elif chart_type == 'heatmap':
                if x_col and y_col:
                    pivot_table = df.pivot_table(values=df.columns[0], index=x_col, columns=y_col, aggfunc='count')
                    fig = px.imshow(pivot_table, title=title)
                else:
                    # Correlation heatmap
                    numeric_cols = df.select_dtypes(include=[np.number]).columns
                    corr_matrix = df[numeric_cols].corr()
                    fig = px.imshow(corr_matrix, text_auto=True, title='Correlation Heatmap')
                    
            elif chart_type == 'sunburst':
                fig = px.sunburst(df, path=[x_col, y_col] if y_col else [x_col], title=title)
                
            else:
                # Default to scatter plot
                fig = px.scatter(df, x=x_col, y=y_col, title=title)
            
            # Update layout
            fig.update_layout(
                template='plotly_white',
                font=dict(size=12),
                title_font_size=16
            )
            
            return {
                'chart_data': fig.to_json(),
                'chart_type': chart_type,
                'success': True
            }
            
        except Exception as e:
            return {
                'error': f'Error creating chart: {str(e)}',
                'success': False
            }
    
    def create_data_overview_charts(self, df):
        """Create overview charts for data exploration"""
        charts = {}
        
        try:
            # Missing values heatmap
            if df.isnull().sum().sum() > 0:
                missing_data = df.isnull().sum()
                missing_data = missing_data[missing_data > 0].sort_values(ascending=False)
                
                fig_missing = px.bar(
                    x=missing_data.values, 
                    y=missing_data.index,
                    orientation='h',
                    title='Missing Values by Column'
                )
                charts['missing_values'] = fig_missing.to_json()
            
            # Data types distribution
            dtype_counts = df.dtypes.value_counts()
            fig_dtypes = px.pie(
                values=dtype_counts.values,
                names=dtype_counts.index.astype(str),
                title='Data Types Distribution'
            )
            charts['data_types'] = fig_dtypes.to_json()
            
            # Numeric columns distribution
            numeric_cols = df.select_dtypes(include=[np.number]).columns[:6]  # Limit to 6 columns
            if len(numeric_cols) > 0:
                fig_dist = make_subplots(
                    rows=2, cols=3,
                    subplot_titles=numeric_cols.tolist()
                )
                
                for i, col in enumerate(numeric_cols):
                    row = i // 3 + 1
                    col_pos = i % 3 + 1
                    
                    fig_dist.add_trace(
                        go.Histogram(x=df[col], name=col, showlegend=False),
                        row=row, col=col_pos
                    )
                
                fig_dist.update_layout(title_text="Numeric Columns Distribution")
                charts['distributions'] = fig_dist.to_json()
            
            # Correlation heatmap for numeric columns
            numeric_cols = df.select_dtypes(include=[np.number]).columns
            if len(numeric_cols) > 1:
                corr_matrix = df[numeric_cols].corr()
                fig_corr = px.imshow(
                    corr_matrix,
                    text_auto=True,
                    title='Correlation Matrix',
                    color_continuous_scale='RdBu'
                )
                charts['correlation'] = fig_corr.to_json()
            
            return charts
            
        except Exception as e:
            return {'error': f'Error creating overview charts: {str(e)}'}
    
    def create_model_evaluation_charts(self, y_true, y_pred, model_name, problem_type='classification'):
        """Create charts for model evaluation"""
        charts = {}
        
        try:
            if problem_type == 'classification':
                # Confusion Matrix
                from sklearn.metrics import confusion_matrix
                cm = confusion_matrix(y_true, y_pred)
                
                fig_cm = px.imshow(
                    cm,
                    text_auto=True,
                    title=f'Confusion Matrix - {model_name}',
                    labels=dict(x="Predicted", y="Actual")
                )
                charts['confusion_matrix'] = fig_cm.to_json()
                
                # ROC Curve (for binary classification)
                if len(np.unique(y_true)) == 2:
                    from sklearn.metrics import roc_curve, auc
                    fpr, tpr, _ = roc_curve(y_true, y_pred)
                    roc_auc = auc(fpr, tpr)
                    
                    fig_roc = go.Figure()
                    fig_roc.add_trace(go.Scatter(
                        x=fpr, y=tpr,
                        mode='lines',
                        name=f'ROC Curve (AUC = {roc_auc:.2f})'
                    ))
                    fig_roc.add_trace(go.Scatter(
                        x=[0, 1], y=[0, 1],
                        mode='lines',
                        line=dict(dash='dash'),
                        name='Random Classifier'
                    ))
                    fig_roc.update_layout(
                        title=f'ROC Curve - {model_name}',
                        xaxis_title='False Positive Rate',
                        yaxis_title='True Positive Rate'
                    )
                    charts['roc_curve'] = fig_roc.to_json()
            
            else:  # regression
                # Actual vs Predicted
                fig_pred = px.scatter(
                    x=y_true, y=y_pred,
                    title=f'Actual vs Predicted - {model_name}',
                    labels={'x': 'Actual', 'y': 'Predicted'}
                )
                # Add perfect prediction line
                min_val, max_val = min(y_true.min(), y_pred.min()), max(y_true.max(), y_pred.max())
                fig_pred.add_trace(go.Scatter(
                    x=[min_val, max_val], y=[min_val, max_val],
                    mode='lines',
                    line=dict(dash='dash', color='red'),
                    name='Perfect Prediction'
                ))
                charts['actual_vs_predicted'] = fig_pred.to_json()
                
                # Residuals plot
                residuals = y_true - y_pred
                fig_residuals = px.scatter(
                    x=y_pred, y=residuals,
                    title=f'Residuals Plot - {model_name}',
                    labels={'x': 'Predicted', 'y': 'Residuals'}
                )
                fig_residuals.add_hline(y=0, line_dash="dash", line_color="red")
                charts['residuals'] = fig_residuals.to_json()
            
            return charts
            
        except Exception as e:
            return {'error': f'Error creating evaluation charts: {str(e)}'}
    
    def create_feature_importance_chart(self, feature_importance, model_name):
        """Create feature importance chart"""
        try:
            if not feature_importance:
                return {'error': 'No feature importance data available'}
            
            features, importance = zip(*feature_importance[:15])  # Top 15 features
            
            fig = px.bar(
                x=list(importance),
                y=list(features),
                orientation='h',
                title=f'Feature Importance - {model_name}'
            )
            fig.update_layout(yaxis={'categoryorder': 'total ascending'})
            
            return {'chart_data': fig.to_json(), 'success': True}
            
        except Exception as e:
            return {'error': f'Error creating feature importance chart: {str(e)}'}
