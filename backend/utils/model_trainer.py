import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, cross_val_score, GridSearchCV
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor
from sklearn.svm import SVC, SVR
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, mean_squared_error, r2_score, classification_report, confusion_matrix
import xgboost as xgb
import joblib
import warnings
warnings.filterwarnings('ignore')

class ModelTrainer:
    def __init__(self):
        self.models = {}
        self.model_configs = {
            'logistic_regression': {
                'model': LogisticRegression(random_state=42),
                'params': {'C': [0.1, 1, 10], 'solver': ['liblinear', 'lbfgs']},
                'type': 'classification'
            },
            'random_forest': {
                'model': RandomForestClassifier(random_state=42),
                'params': {'n_estimators': [50, 100, 200], 'max_depth': [None, 10, 20]},
                'type': 'classification'
            },
            'decision_tree': {
                'model': DecisionTreeClassifier(random_state=42),
                'params': {'max_depth': [None, 5, 10, 20], 'min_samples_split': [2, 5, 10]},
                'type': 'classification'
            },
            'svm': {
                'model': SVC(random_state=42),
                'params': {'C': [0.1, 1, 10], 'kernel': ['linear', 'rbf']},
                'type': 'classification'
            },
            'knn': {
                'model': KNeighborsClassifier(),
                'params': {'n_neighbors': [3, 5, 7, 9], 'weights': ['uniform', 'distance']},
                'type': 'classification'
            },
            'xgboost': {
                'model': xgb.XGBClassifier(random_state=42),
                'params': {'n_estimators': [50, 100], 'max_depth': [3, 6], 'learning_rate': [0.1, 0.2]},
                'type': 'classification'
            },
            'random_forest_reg': {
                'model': RandomForestRegressor(random_state=42),
                'params': {'n_estimators': [50, 100, 200], 'max_depth': [None, 10, 20]},
                'type': 'regression'
            },
            'decision_tree_reg': {
                'model': DecisionTreeRegressor(random_state=42),
                'params': {'max_depth': [None, 5, 10, 20], 'min_samples_split': [2, 5, 10]},
                'type': 'regression'
            },
            'svm_reg': {
                'model': SVR(),
                'params': {'C': [0.1, 1, 10], 'kernel': ['linear', 'rbf']},
                'type': 'regression'
            },
            'knn_reg': {
                'model': KNeighborsRegressor(),
                'params': {'n_neighbors': [3, 5, 7, 9], 'weights': ['uniform', 'distance']},
                'type': 'regression'
            }
        }
    
    def determine_problem_type(self, y):
        """Determine if it's a classification or regression problem"""
        if y.dtype == 'object' or len(y.unique()) < 20:
            return 'classification'
        else:
            return 'regression'
    
    def prepare_data(self, df, target_column):
        """Prepare data for training"""
        # Separate features and target
        X = df.drop(columns=[target_column])
        y = df[target_column]
        
        # Handle categorical variables in features
        categorical_cols = X.select_dtypes(include=['object']).columns
        original_cols = X.columns.tolist()
        for col in categorical_cols:
            X = pd.get_dummies(X, columns=[col], prefix=col)
            
        feature_names = X.columns.tolist()
        le = None
        
        # Handle categorical target for classification
        if self.determine_problem_type(y) == 'classification' and y.dtype == 'object':
            from sklearn.preprocessing import LabelEncoder
            le = LabelEncoder()
            y = pd.Series(le.fit_transform(y), name=target_column)
        
        return X, y, le, original_cols, feature_names
    
    def train_models(self, df, target_column, model_types=None, test_size=0.2, use_grid_search=True):
        """Train multiple models and return results"""
        if target_column not in df.columns:
            raise ValueError(f"Target column '{target_column}' not found in dataset")
        
        # Prepare data
        X, y, le, original_cols, feature_names = self.prepare_data(df, target_column)
        problem_type = self.determine_problem_type(df[target_column])
        
        # Split data
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, random_state=42, 
            stratify=y if problem_type == 'classification' else None
        )
        
        # Filter models based on problem type
        if model_types is None:
            if problem_type == 'classification':
                model_types = ['logistic_regression', 'random_forest', 'decision_tree', 'svm', 'knn', 'xgboost']
            else:
                model_types = ['random_forest_reg', 'decision_tree_reg', 'svm_reg', 'knn_reg']
        
        results = {'models': {}, 'metrics': {}, 'best_model': None, 'feature_names': feature_names, 'label_encoder': le}
        best_score = -np.inf if problem_type == 'classification' else np.inf
        
        for model_name in model_types:
            if model_name not in self.model_configs:
                continue
                
            config = self.model_configs[model_name]
            if config['type'] != problem_type:
                continue
            
            try:
                print(f"Training {model_name}...")
                
                if use_grid_search:
                    # Grid search for best parameters
                    grid_search = GridSearchCV(
                        config['model'], 
                        config['params'], 
                        cv=5, 
                        scoring='accuracy' if problem_type == 'classification' else 'r2',
                        n_jobs=-1
                    )
                    grid_search.fit(X_train, y_train)
                    model = grid_search.best_estimator_
                else:
                    model = config['model']
                    model.fit(X_train, y_train)
                
                # Make predictions
                y_pred = model.predict(X_test)
                
                # Calculate metrics
                if problem_type == 'classification':
                    metrics = {
                        'accuracy': accuracy_score(y_test, y_pred),
                        'precision': precision_score(y_test, y_pred, average='weighted', zero_division=0),
                        'recall': recall_score(y_test, y_pred, average='weighted', zero_division=0),
                        'f1_score': f1_score(y_test, y_pred, average='weighted', zero_division=0)
                    }
                    score = metrics['accuracy']
                    
                    # Add confusion matrix
                    try:
                        cm = confusion_matrix(y_test, y_pred)
                        metrics['confusion_matrix'] = cm.tolist()
                    except:
                        pass
                        
                else:
                    metrics = {
                        'mse': mean_squared_error(y_test, y_pred),
                        'rmse': np.sqrt(mean_squared_error(y_test, y_pred)),
                        'r2_score': r2_score(y_test, y_pred)
                    }
                    score = metrics['r2_score']
                
                # Cross-validation score
                cv_scores = cross_val_score(
                    model, X_train, y_train, cv=5,
                    scoring='accuracy' if problem_type == 'classification' else 'r2'
                )
                metrics['cv_mean'] = cv_scores.mean()
                metrics['cv_std'] = cv_scores.std()
                
                # Store results
                results['models'][model_name] = model
                results['metrics'][model_name] = metrics
                
                # Track best model
                if problem_type == 'classification' and score > best_score:
                    best_score = score
                    results['best_model'] = model_name
                elif problem_type == 'regression' and score > best_score:
                    best_score = score
                    results['best_model'] = model_name
                    
            except Exception as e:
                print(f"Error training {model_name}: {str(e)}")
                continue
        
        return results
    
    def get_feature_importance(self, model, feature_names):
        """Get feature importance from trained model"""
        try:
            if hasattr(model, 'feature_importances_'):
                importance = model.feature_importances_
            elif hasattr(model, 'coef_'):
                importance = np.abs(model.coef_).flatten()
            else:
                return None
            
            feature_importance = dict(zip(feature_names, importance))
            return sorted(feature_importance.items(), key=lambda x: x[1], reverse=True)
        except:
            return None
    
    def predict_single(self, model, input_data):
        """Make prediction for single instance"""
        try:
            prediction = model.predict([input_data])
            if hasattr(model, 'predict_proba'):
                probabilities = model.predict_proba([input_data])
                return {
                    'prediction': prediction[0],
                    'probabilities': probabilities[0].tolist()
                }
            else:
                return {'prediction': prediction[0]}
        except Exception as e:
            raise ValueError(f"Prediction error: {str(e)}")

    def encode_prediction_input(self, input_df, feature_names):
        """Encode input dataframe for prediction to match training features."""
        categorical_cols = input_df.select_dtypes(include=['object']).columns
        for col in categorical_cols:
            input_df = pd.get_dummies(input_df, columns=[col], prefix=col)
        # Align with training features, filling missing dummy columns with False/0
        input_df = input_df.reindex(columns=feature_names, fill_value=0)
        return input_df
    
    def save_model(self, model, filepath):
        """Save trained model to file"""
        joblib.dump(model, filepath)
        return filepath
    
    def load_model(self, filepath):
        """Load trained model from file"""
        return joblib.load(filepath)
