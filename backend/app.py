from flask import Flask, request, jsonify
from flask_cors import CORS
import pandas as pd
import numpy as np
import os
import json
from datetime import datetime
from werkzeug.utils import secure_filename
import logging
import traceback
import joblib
import pickle
import io
import base64

# Import ML utilities
from utils.data_processor import DataProcessor
from utils.model_trainer import ModelTrainer
from utils.visualizer import Visualizer

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = Flask(__name__)
CORS(app, origins=["http://localhost:8501", "http://127.0.0.1:8501"])

# Configuration
UPLOAD_FOLDER = '../data'
MODEL_FOLDER = '../models'
REPORT_FOLDER = '../reports'
ALLOWED_EXTENSIONS = {'csv', 'xlsx', 'xls', 'json'}

# Create directories if they don't exist
for folder in [UPLOAD_FOLDER, MODEL_FOLDER, REPORT_FOLDER]:
    os.makedirs(folder, exist_ok=True)

app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER
app.config['MAX_CONTENT_LENGTH'] = 100 * 1024 * 1024  # 100MB max file size

# Global variables to store current dataset and models
current_dataset = None
trained_models = {}
experiment_history = []
data_processor = DataProcessor()
model_trainer = ModelTrainer()
visualizer = Visualizer()

def make_json_safe(value):
    """Convert NumPy/Pandas values into JSON-serializable Python types."""
    if isinstance(value, dict):
        return {k: make_json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [make_json_safe(v) for v in value]
    if isinstance(value, (np.integer, np.floating)):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, pd.Timestamp):
        return value.isoformat()
    return value

def allowed_file(filename):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS

@app.route('/api/health', methods=['GET'])
def health_check():
    """Health check endpoint"""
    try:
        return jsonify({
            'status': 'healthy', 
            'timestamp': datetime.now().isoformat(),
            'version': '1.0.0',
            'services': {
                'data_processor': 'active',
                'model_trainer': 'active',
                'visualizer': 'active'
            }
        })
    except Exception as e:
        logger.error(f"Health check failed: {str(e)}")
        return jsonify({'status': 'unhealthy', 'error': str(e)}), 500

@app.route('/api/upload', methods=['POST'])
def upload_file():
    """Upload and process dataset file"""
    global current_dataset
    
    try:
        if 'file' not in request.files:
            return jsonify({'error': 'No file provided'}), 400
        
        file = request.files['file']
        if file.filename == '':
            return jsonify({'error': 'No file selected'}), 400
        
        if not allowed_file(file.filename):
            return jsonify({'error': f'Invalid file type. Allowed types: {", ".join(ALLOWED_EXTENSIONS)}'}), 400
        
        filename = secure_filename(file.filename)
        filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
        file.save(filepath)
        
        logger.info(f"File uploaded: {filename}")
        
        # Load dataset based on file type
        if filename.endswith('.csv'):
            df = pd.read_csv(filepath)
        elif filename.endswith(('.xlsx', '.xls')):
            df = pd.read_excel(filepath)
        elif filename.endswith('.json'):
            df = pd.read_json(filepath)
        else:
            return jsonify({'error': 'Unsupported file format'}), 400
        
        # Validate dataset
        if df.empty:
            return jsonify({'error': 'Dataset is empty'}), 400
        
        if df.shape[0] > 1000000:  # 1M rows limit
            return jsonify({'error': 'Dataset too large. Maximum 1,000,000 rows allowed.'}), 400
        
        current_dataset = df
        
        # Get comprehensive dataset info
        info = {
            'filename': filename,
            'shape': df.shape,
            'columns': df.columns.tolist(),
            'dtypes': df.dtypes.astype(str).to_dict(),
            'null_counts': df.isnull().sum().to_dict(),
            'null_percentages': (df.isnull().sum() / len(df) * 100).round(2).to_dict(),
            'memory_usage': df.memory_usage(deep=True).sum(),
            'memory_usage_mb': round(df.memory_usage(deep=True).sum() / 1024**2, 2),
            'duplicate_rows': df.duplicated().sum(),
            'numeric_columns': df.select_dtypes(include=[np.number]).columns.tolist(),
            'categorical_columns': df.select_dtypes(include=['object']).columns.tolist(),
            'preview': df.head(10).to_dict('records')
        }
        
        logger.info(f"Dataset processed successfully: {df.shape[0]} rows, {df.shape[1]} columns")
        return jsonify({'success': True, 'data': make_json_safe(info)})
        
    except pd.errors.EmptyDataError:
        return jsonify({'error': 'File is empty or corrupted'}), 400
    except pd.errors.ParserError as e:
        return jsonify({'error': f'Error parsing file: {str(e)}'}), 400
    except Exception as e:
        logger.error(f"Upload error: {str(e)}")
        logger.error(traceback.format_exc())
        return jsonify({'error': f'Error processing file: {str(e)}'}), 500

@app.route('/api/dataset/info', methods=['GET'])
def get_dataset_info():
    """Get comprehensive dataset information"""
    global current_dataset
    
    if current_dataset is None:
        return jsonify({'error': 'No dataset loaded'}), 400
    
    try:
        info = data_processor.get_dataset_info(current_dataset)
        logger.info("Dataset info retrieved successfully")
        return jsonify(info)
    except Exception as e:
        logger.error(f"Error getting dataset info: {str(e)}")
        return jsonify({'error': f'Error retrieving dataset info: {str(e)}'}), 500

@app.route('/api/dataset/statistics', methods=['GET'])
def get_statistics():
    global current_dataset
    
    if current_dataset is None:
        return jsonify({'error': 'No dataset loaded'}), 400
    
    try:
        stats = data_processor.get_statistics(current_dataset)
        return jsonify(stats)
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/api/dataset/clean/preview', methods=['POST'])
def preview_clean_dataset():
    """Preview the effects of cleaning without applying them"""
    global current_dataset

    if current_dataset is None:
        return jsonify({'error': 'No dataset loaded'}), 400

    try:
        options = request.json
        # Perform cleaning on a copy, don't modify global state
        cleaned_df = data_processor.clean_data(current_dataset.copy(), options)

        return jsonify({
            'success': True,
            'message': 'Preview generated successfully',
            'new_shape': cleaned_df.shape,
            'missing_values': int(cleaned_df.isnull().sum().sum()),
            'duplicates': int(cleaned_df.duplicated().sum())
        })
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/api/dataset/clean', methods=['POST'])
def clean_dataset():
    global current_dataset
    
    if current_dataset is None:
        return jsonify({'error': 'No dataset loaded'}), 400
    
    try:
        options = request.json
        cleaned_df = data_processor.clean_data(current_dataset, options)
        current_dataset = cleaned_df

        # Return the cleaned dataframe to the frontend
        cleaned_df_json = cleaned_df.to_json(orient='split')
        
        return jsonify({
            'success': True,
            'message': 'Dataset cleaned successfully',
            'new_shape': cleaned_df.shape,
            'cleaned_data': cleaned_df_json
        })
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/api/feature/encode', methods=['POST'])
def encode_features():
    global current_dataset
    if current_dataset is None:
        return jsonify({'error': 'No dataset loaded'}), 400
    try:
        config = request.json
        encoded_df = data_processor.encode_features(current_dataset, config)
        current_dataset = encoded_df
        return jsonify({
            'success': True,
            'message': 'Encoding applied successfully',
            'new_shape': encoded_df.shape,
            'encoded_data': encoded_df.to_json(orient='split')
        })
    except Exception as e:
        logger.error(f"Encoding error: {str(e)}")
        return jsonify({'error': str(e)}), 500

@app.route('/api/feature/scale', methods=['POST'])
def scale_features():
    global current_dataset
    if current_dataset is None:
        return jsonify({'error': 'No dataset loaded'}), 400
    try:
        config = request.json
        scaled_df = data_processor.scale_features(current_dataset, config)
        current_dataset = scaled_df
        return jsonify({
            'success': True,
            'message': 'Scaling applied successfully',
            'scaled_data': scaled_df.to_json(orient='split')
        })
    except Exception as e:
        logger.error(f"Scaling error: {str(e)}")
        return jsonify({'error': str(e)}), 500

@app.route('/api/feature/analyze', methods=['POST'])
def analyze_features():
    global current_dataset
    if current_dataset is None:
        return jsonify({'error': 'No dataset loaded'}), 400
    try:
        config = request.json
        analysis_results = data_processor.analyze_features(current_dataset, config)
        return jsonify({
            'success': True,
            'results': analysis_results
        })
    except Exception as e:
        logger.error(f"Feature analysis error: {str(e)}")
        return jsonify({'error': str(e)}), 500

@app.route('/api/feature/select', methods=['POST'])
def select_features():
    global current_dataset
    if current_dataset is None:
        return jsonify({'error': 'No dataset loaded'}), 400
    try:
        config = request.json
        features_to_keep = config.get('features')
        current_dataset = current_dataset[features_to_keep]
        return jsonify({
            'success': True,
            'message': 'Feature selection applied successfully',
            'new_shape': current_dataset.shape,
            'selected_data': current_dataset.to_json(orient='split')
        })
    except Exception as e:
        logger.error(f"Feature selection error: {str(e)}")
        return jsonify({'error': str(e)}), 500

@app.route('/api/visualize', methods=['POST'])
def create_visualization():
    global current_dataset
    
    if current_dataset is None:
        return jsonify({'error': 'No dataset loaded'}), 400
    
    try:
        viz_config = request.json or {}

        chart_type_map = {
            'Scatter Plot': 'scatter',
            'Bar Chart': 'bar',
            'Histogram': 'histogram',
            'Box Plot': 'box',
            'Pie Chart': 'pie',
            'Correlation Heatmap': 'heatmap',
            'Line Chart': 'line'
        }

        normalized_config = {
            'chart_type': chart_type_map.get(viz_config.get('chart_type'), viz_config.get('chart_type', 'scatter')),
            'x_column': viz_config.get('x_axis'),
            'y_column': viz_config.get('y_axis'),
            'color_column': viz_config.get('color')
        }

        if viz_config.get('names'):
            normalized_config['x_column'] = viz_config.get('names')
        if viz_config.get('values'):
            normalized_config['y_column'] = viz_config.get('values')

        chart_result = visualizer.create_chart(current_dataset, normalized_config)
        if not chart_result.get('success', False):
            return jsonify({'success': False, 'error': chart_result.get('error', 'Failed to create chart')}), 400

        chart_payload = chart_result.get('chart_data')
        if isinstance(chart_payload, str):
            chart_payload = json.loads(chart_payload)

        return jsonify({'success': True, 'chart_data': chart_payload})
    except Exception as e:
        logger.error(f"Visualization error: {str(e)}")
        logger.error(traceback.format_exc())
        return jsonify({'success': False, 'error': str(e)}), 500

@app.route('/api/models/available', methods=['GET'])
def get_available_models():
    """Get list of available models"""
    try:
        models = {
            'classification': [
                {'id': 'logistic_regression', 'name': 'Logistic Regression', 'description': 'Linear classification model'},
                {'id': 'random_forest', 'name': 'Random Forest', 'description': 'Ensemble tree-based model'},
                {'id': 'decision_tree', 'name': 'Decision Tree', 'description': 'Single tree classifier'},
                {'id': 'svm', 'name': 'Support Vector Machine', 'description': 'Kernel-based classifier'},
                {'id': 'knn', 'name': 'K-Nearest Neighbors', 'description': 'Distance-based classifier'},
                {'id': 'xgboost', 'name': 'XGBoost', 'description': 'Gradient boosting classifier'}
            ],
            'regression': [
                {'id': 'random_forest_reg', 'name': 'Random Forest', 'description': 'Ensemble tree-based regressor'},
                {'id': 'decision_tree_reg', 'name': 'Decision Tree', 'description': 'Single tree regressor'},
                {'id': 'svm_reg', 'name': 'Support Vector Machine', 'description': 'Kernel-based regressor'},
                {'id': 'knn_reg', 'name': 'K-Nearest Neighbors', 'description': 'Distance-based regressor'}
            ]
        }
        return jsonify(models)
    except Exception as e:
        logger.error(f"Error getting available models: {str(e)}")
        return jsonify({'error': str(e)}), 500

@app.route('/api/train', methods=['POST'])
def train_models():
    """Train machine learning models"""
    global current_dataset, trained_models
    
    if current_dataset is None:
        return jsonify({'error': 'No dataset loaded'}), 400
    
    try:
        config = request.json
        target_column = config.get('target_column')
        model_types = config.get('model_types', ['logistic_regression', 'random_forest'])
        test_size = config.get('test_size', 0.2)
        use_grid_search = config.get('use_grid_search', True)
        
        if not target_column:
            return jsonify({'error': 'Target column is required'}), 400
        
        if target_column not in current_dataset.columns:
            return jsonify({'error': f'Target column "{target_column}" not found in dataset'}), 400
        
        logger.info(f"Training models for target: {target_column}")
        logger.info(f"Models: {model_types}")
        
        results = model_trainer.train_models(
            current_dataset, 
            target_column, 
            model_types, 
            test_size,
            use_grid_search
        )
        
        experiment_id = f"exp_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
        
        # Save experiment to history
        experiment = {
            'id': experiment_id,
            'timestamp': datetime.now().isoformat(),
            'target_column': target_column,
            'models_trained': list(results['models'].keys()),
            'best_model': results['best_model'],
            'metrics': results['metrics'],
        }
        experiment_history.append(experiment)
        
        # Store models with their metadata
        for m_name, model_obj in results['models'].items():
            trained_models[f"{experiment_id}::{m_name}"] = {
                'model': model_obj,
                'feature_names': results.get('feature_names', []),
                'label_encoder': results.get('label_encoder')
            }
        
        logger.info(f"Training completed. Best model: {results['best_model']}")
        
        return jsonify({
            'success': True,
            'experiment_id': experiment_id,
            'results': results['metrics'],
            'best_model': results['best_model'],
            'target_column': target_column,
            'trained_models': list(results['models'].keys()),
            'feature_names': results.get('feature_names', [])
        })
        
    except ValueError as e:
        logger.error(f"Validation error: {str(e)}")
        return jsonify({'error': str(e)}), 400
    except Exception as e:
        logger.error(f"Training error: {str(e)}")
        logger.error(traceback.format_exc())
        return jsonify({'error': f'Error training models: {str(e)}'}), 500

@app.route('/api/experiments', methods=['GET'])
def get_experiments():
    return jsonify({'success': True, 'experiments': experiment_history})

@app.route('/api/feature_importance', methods=['POST'])
def get_feature_importance():
    """Get feature importance for a selected trained model."""
    global model_trainer, trained_models

    try:
        data = request.json
        model_name = data.get('model_name')
        experiment_id = data.get('experiment_id')
        
        if not model_name:
            return jsonify({'error': 'Model name is required'}), 400

        # Construct key if experiment_id is provided, otherwise fall back (for backward compatibility if needed)
        model_key = f"{experiment_id}::{model_name}" if experiment_id else model_name
        
        if model_key not in trained_models:
            # Fallback search if standard format not provided
            found = False
            for k in trained_models.keys():
                if k.endswith(model_name):
                    model_key = k
                    found = True
                    break
            if not found:
                return jsonify({'error': f'Model "{model_name}" not found'}), 400

        model_data = trained_models[model_key]
        importance_data = model_trainer.get_feature_importance(model_data['model'], model_data['feature_names'])
        
        return jsonify({'success': True, 'feature_importance': importance_data})
    except Exception as e:
        logger.error(f"Feature importance error: {str(e)}")
        return jsonify({'error': str(e), 'success': False}), 500

@app.route('/api/predict', methods=['POST'])
def make_prediction():
    global trained_models
    global model_trainer
    
    if not trained_models:
        return jsonify({'error': 'No trained models available'}), 400
    
    try:
        data = request.json
        model_name = data.get('model_name')
        experiment_id = data.get('experiment_id')
        input_data = data.get('input_data')
        
        if not model_name or not input_data:
            return jsonify({'error': 'Model name and input data are required'}), 400

        model_key = f"{experiment_id}::{model_name}" if experiment_id else model_name
        
        if model_key not in trained_models:
            found = False
            for k in trained_models.keys():
                if k.endswith(model_name):
                    model_key = k
                    found = True
                    break
            if not found:
                return jsonify({'error': f'Model "{model_name}" not found'}), 400
        
        model_data = trained_models[model_key]
        model = model_data['model']

        input_df = pd.DataFrame([input_data])
        input_df = model_trainer.encode_prediction_input(input_df, model_data['feature_names'])
        
        prediction = model.predict(input_df)

        response_data = {
            'success': True,
            'prediction': prediction.tolist(),
            'model_used': model_name
        }

        if hasattr(model, 'predict_proba'):
            probabilities = model.predict_proba(input_df)
            response_data['probabilities'] = probabilities.tolist()
            
        if model_data.get('label_encoder') is not None:
            response_data['class_labels'] = model_data['label_encoder'].classes_.tolist()
            # Convert numeric prediction back to label if it's a single value array
            try:
                response_data['prediction_label'] = model_data['label_encoder'].inverse_transform(prediction).tolist()
            except:
                pass

        return jsonify(response_data)

    except Exception as e:
        logger.error(f"Prediction error: {str(e)}")
        logger.error(traceback.format_exc())
        return jsonify({'error': str(e), 'success': False}), 500

@app.route('/api/export/model', methods=['POST'])
def export_model():
    global trained_models
    try:
        data = request.json
        model_name = data.get('model_name')
        export_format = data.get('format', 'joblib')
        
        if model_name not in trained_models:
            return jsonify({'error': f'Model {model_name} not found'}), 400
        
        model = trained_models[model_name]
        buffer = io.BytesIO()

        if export_format == 'pickle':
            pickle.dump(model, buffer)
            filename = f'{model_name}_{datetime.now().strftime("%Y%m%d_%H%M%S")}.pkl'
        else: # default to joblib
            joblib.dump(model, buffer)
            filename = f'{model_name}_{datetime.now().strftime("%Y%m%d_%H%M%S")}.joblib'

        buffer.seek(0)
        model_b64 = base64.b64encode(buffer.read()).decode('utf-8')

        return jsonify({
            'success': True,
            'message': f'Model {model_name} prepared for download',
            'filename': filename,
            'file_content': model_b64
        })

    except Exception as e:
        logger.error(f"Model export error: {str(e)}")
        logger.error(traceback.format_exc())
        return jsonify({'error': str(e)}), 500

if __name__ == '__main__':
    app.run(debug=True, use_reloader=False, host='0.0.0.0', port=5000)
