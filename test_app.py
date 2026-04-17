#!/usr/bin/env python3
"""
Comprehensive test suite for the ML Made Easy application using pytest.
"""

import pytest
import requests
import pandas as pd
import numpy as np
from io import StringIO

BASE_URL = "http://localhost:5000/api"
FRONTEND_URL = "http://localhost:8501"

@pytest.fixture(scope="module")
def api_client():
    """
    Fixture to provide an API client (requests.Session) and check backend health.
    Fails the test suite if the backend is not available.
    """
    try:
        response = requests.get(f"{BASE_URL}/health", timeout=5)
        response.raise_for_status()
        print("\n✅ Backend is healthy. Starting tests.")
        return requests.Session()
    except requests.exceptions.RequestException as e:
        pytest.fail(f"❌ Cannot connect to backend at {BASE_URL}. Make sure it's running. Error: {e}")

@pytest.fixture
def sample_csv_file():
    """Fixture to create a sample CSV file in memory for testing."""
    np.random.seed(42)
    data = {
        'feature1': np.random.rand(100),
        'feature2': np.random.rand(100),
        'feature3': np.random.rand(100),
        'target': np.random.randint(0, 2, 100)
    }
    df = pd.DataFrame(data)
    csv_data = df.to_csv(index=False)
    return {'file': ('test_data.csv', StringIO(csv_data), 'text/csv')}

def test_health_check(api_client):
    """Test the health check endpoint."""
    response = api_client.get(f"{BASE_URL}/health")
    assert response.status_code == 200
    data = response.json()
    assert data['status'] == 'healthy'
    assert 'services' in data

def test_available_models(api_client):
    """Test the available models endpoint."""
    response = api_client.get(f"{BASE_URL}/models/available")
    assert response.status_code == 200
    models = response.json()
    assert 'classification' in models
    assert 'regression' in models
    assert len(models['classification']) > 0

def test_upload_success(api_client, sample_csv_file):
    """Test successful file upload."""
    response = api_client.post(f"{BASE_URL}/upload", files=sample_csv_file)
    assert response.status_code == 200
    data = response.json()
    assert data['success'] is True
    assert data['data']['shape'] == [100, 4]

def test_upload_invalid_file_type(api_client):
    """Test uploading a file with an invalid extension."""
    files = {'file': ('test.txt', StringIO("some text"), 'text/plain')}
    response = api_client.post(f"{BASE_URL}/upload", files=files)
    assert response.status_code == 400
    data = response.json()
    assert data.get('success') is not True
    assert 'Invalid file type' in data['error']

def test_dataset_endpoints_after_upload(api_client, sample_csv_file):
    """Test various dataset endpoints that require an uploaded dataset."""
    # Upload a file first to set the state on the backend
    upload_response = api_client.post(f"{BASE_URL}/upload", files=sample_csv_file)
    assert upload_response.status_code == 200, "Prerequisite: File upload failed"

    # Test /dataset/info
    info_response = api_client.get(f"{BASE_URL}/dataset/info")
    assert info_response.status_code == 200
    info_data = info_response.json()
    assert info_data['shape'] == [100, 4]
    assert 'numeric_columns' in info_data

    # Test /dataset/statistics
    stats_response = api_client.get(f"{BASE_URL}/dataset/statistics")
    assert stats_response.status_code == 200
    stats_data = stats_response.json()
    assert 'numeric_stats' in stats_data
    assert 'feature1' in stats_data['numeric_stats']

def test_data_cleaning(api_client):
    """Test the data cleaning preview and apply endpoints."""
    # Create a dataset with known issues (missing values, duplicates)
    data = {
        'A': [1, 2, np.nan, 4, 1],
        'B': [1.1, 2.2, 3.3, np.nan, 1.1],
        'C': ['x', 'y', 'x', 'z', 'x']
    }
    df = pd.DataFrame(data)
    csv_data = df.to_csv(index=False)
    files = {'file': ('dirty_data.csv', StringIO(csv_data), 'text/csv')}
    
    upload_response = api_client.post(f"{BASE_URL}/upload", files=files)
    assert upload_response.status_code == 200, "Prerequisite: File upload failed"

    cleaning_options = {
        'handle_missing': True,
        'numeric_strategy': 'mean',
        'categorical_strategy': 'mode',
        'remove_duplicates': True,
        'handle_outliers': False,
        'null_threshold': 1.0
    }

    # Test preview
    preview_response = api_client.post(f"{BASE_URL}/dataset/clean/preview", json=cleaning_options)
    assert preview_response.status_code == 200
    preview_data = preview_response.json()
    assert preview_data['success'] is True
    assert preview_data['missing_values'] == 0
    assert preview_data['duplicates'] == 0
    assert preview_data['new_shape'] == [4, 3] # 5 rows -> 4 after duplicate removal

    # Test apply
    apply_response = api_client.post(f"{BASE_URL}/dataset/clean", json=cleaning_options)
    assert apply_response.status_code == 200
    apply_data = apply_response.json()
    assert apply_data['success'] is True
    assert 'cleaned_data' in apply_data
    
    # Verify the backend state was updated by checking info again
    info_response = api_client.get(f"{BASE_URL}/dataset/info")
    assert info_response.status_code == 200
    info_data = info_response.json()
    assert info_data['shape'] == [4, 3]
    assert info_data['null_counts']['A'] == 0
    assert info_data['duplicate_rows'] == 0

def test_model_training_happy_path(api_client, sample_csv_file):
    """Test the model training endpoint with a valid configuration."""
    api_client.post(f"{BASE_URL}/upload", files=sample_csv_file)

    train_config = {
        'target_column': 'target',
        'model_types': ['logistic_regression', 'random_forest'],
        'test_size': 0.2,
        'use_grid_search': False
    }

    response = api_client.post(f"{BASE_URL}/train", json=train_config, timeout=30)
    assert response.status_code == 200
    data = response.json()
    assert data['success'] is True
    assert 'best_model' in data
    assert 'logistic_regression' in data['results']
    assert 'random_forest' in data['trained_models']

def test_train_model_invalid_target(api_client, sample_csv_file):
    """Test training with a non-existent target column, expecting an error."""
    api_client.post(f"{BASE_URL}/upload", files=sample_csv_file)

    train_config = {'target_column': 'non_existent_column', 'model_types': ['logistic_regression']}
    response = api_client.post(f"{BASE_URL}/train", json=train_config)
    assert response.status_code == 400
    data = response.json()
    assert 'not found in dataset' in data['error']

def test_frontend_accessible():
    """Test frontend accessibility and check for key content."""
    try:
        response = requests.get(FRONTEND_URL, timeout=5)
        assert response.status_code == 200
        # A simple check to ensure the main page content is being rendered
        assert "ML Made Easy" in response.text
        assert "Upload your dataset" in response.text
    except requests.exceptions.ConnectionError:
        pytest.fail(f"❌ Cannot connect to frontend at {FRONTEND_URL}. Make sure Streamlit is running.")
