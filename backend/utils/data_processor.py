import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler, MinMaxScaler, LabelEncoder, OneHotEncoder
from sklearn.impute import SimpleImputer
from scipy import stats
import warnings
warnings.filterwarnings('ignore')

class DataProcessor:
    def __init__(self):
        self.scalers = {}
        self.encoders = {}
        
    def get_dataset_info(self, df):
        """Get comprehensive dataset information"""
        info = {
            'shape': df.shape,
            'columns': df.columns.tolist(),
            'dtypes': df.dtypes.astype(str).to_dict(),
            'null_counts': df.isnull().sum().to_dict(),
            'null_percentages': (df.isnull().sum() / len(df) * 100).round(2).to_dict(),
            'memory_usage_mb': round(df.memory_usage(deep=True).sum() / 1024**2, 2),
            'duplicate_rows': df.duplicated().sum(),
            'numeric_columns': df.select_dtypes(include=[np.number]).columns.tolist(),
            'categorical_columns': df.select_dtypes(include=['object']).columns.tolist(),
            'datetime_columns': df.select_dtypes(include=['datetime64']).columns.tolist()
        }
        return info
    
    def get_statistics(self, df):
        """Get detailed statistics for the dataset"""
        stats_dict = {}
        
        # Numeric columns statistics
        numeric_cols = df.select_dtypes(include=[np.number]).columns
        if len(numeric_cols) > 0:
            numeric_stats = df[numeric_cols].describe().to_dict()
            
            # Add additional statistics
            for col in numeric_cols:
                if col not in stats_dict:
                    stats_dict[col] = {}
                
                stats_dict[col].update(numeric_stats[col])
                stats_dict[col]['skewness'] = df[col].skew()
                stats_dict[col]['kurtosis'] = df[col].kurtosis()
                
                # Outlier detection using IQR
                Q1 = df[col].quantile(0.25)
                Q3 = df[col].quantile(0.75)
                IQR = Q3 - Q1
                lower_bound = Q1 - 1.5 * IQR
                upper_bound = Q3 + 1.5 * IQR
                outliers = df[(df[col] < lower_bound) | (df[col] > upper_bound)][col]
                stats_dict[col]['outliers_count'] = len(outliers)
                stats_dict[col]['outliers_percentage'] = round(len(outliers) / len(df) * 100, 2)
        
        # Categorical columns statistics
        categorical_cols = df.select_dtypes(include=['object']).columns
        for col in categorical_cols:
            if col not in stats_dict:
                stats_dict[col] = {}
            
            value_counts = df[col].value_counts()
            stats_dict[col]['unique_values'] = df[col].nunique()
            stats_dict[col]['most_frequent'] = value_counts.index[0] if len(value_counts) > 0 else None
            stats_dict[col]['most_frequent_count'] = value_counts.iloc[0] if len(value_counts) > 0 else 0
            stats_dict[col]['value_counts'] = value_counts.head(10).to_dict()
        
        return stats_dict
    
    def clean_data(self, df, options):
        """Clean dataset based on provided options"""
        cleaned_df = df.copy()
        
        # Handle missing values
        if options.get('handle_missing', True):
            numeric_cols = cleaned_df.select_dtypes(include=[np.number]).columns.tolist()
            categorical_cols = cleaned_df.select_dtypes(include=['object']).columns.tolist()
            
            numeric_strategy = options.get('numeric_strategy', 'median')
            if numeric_strategy == 'median':
                for col in numeric_cols:
                    cleaned_df[col].fillna(cleaned_df[col].median(), inplace=True)
            elif numeric_strategy == 'mean':
                for col in numeric_cols:
                    cleaned_df[col].fillna(cleaned_df[col].mean(), inplace=True)
            elif numeric_strategy == 'drop':
                cleaned_df.dropna(subset=numeric_cols, inplace=True)
            elif numeric_strategy == 'knn':
                from sklearn.impute import KNNImputer
                imputer = KNNImputer(n_neighbors=5)
                if len(numeric_cols) > 0:
                    cleaned_df[numeric_cols] = imputer.fit_transform(cleaned_df[numeric_cols])
            
            categorical_strategy = options.get('categorical_strategy', 'mode')
            if categorical_strategy == 'mode':
                for col in categorical_cols:
                    mode_value = cleaned_df[col].mode()
                    if len(mode_value) > 0:
                        cleaned_df[col].fillna(mode_value[0], inplace=True)
            elif categorical_strategy == 'drop':
                cleaned_df.dropna(subset=categorical_cols, inplace=True)
        
        # Remove duplicates
        if options.get('remove_duplicates', True):
            cleaned_df = cleaned_df.drop_duplicates()
        
        # Remove columns with high null percentage
        null_threshold = options.get('null_threshold', 0.5)
        if null_threshold < 1.0:
            null_percentages = cleaned_df.isnull().sum() / len(cleaned_df)
            cols_to_drop = null_percentages[null_percentages > null_threshold].index
            cleaned_df = cleaned_df.drop(columns=cols_to_drop)
        
        # Handle outliers
        if options.get('handle_outliers', False):
            numeric_cols = cleaned_df.select_dtypes(include=[np.number]).columns
            for col in numeric_cols:
                Q1 = cleaned_df[col].quantile(0.25)
                Q3 = cleaned_df[col].quantile(0.75)
                IQR = Q3 - Q1
                lower_bound = Q1 - 1.5 * IQR
                upper_bound = Q3 + 1.5 * IQR
                
                if options.get('outlier_method', 'clip') == 'clip':
                    cleaned_df[col] = cleaned_df[col].clip(lower_bound, upper_bound)
                elif options.get('outlier_method') == 'remove':
                    cleaned_df = cleaned_df[(cleaned_df[col] >= lower_bound) & (cleaned_df[col] <= upper_bound)]
        
        return cleaned_df
    
    def analyze_features(self, df, config):
        """Analyze feature importance/relevance"""
        from sklearn.feature_selection import SelectKBest, f_classif, f_regression
        target_col = config.get('target_column')
        method = config.get('method')
        
        if not target_col or target_col not in df.columns:
            raise ValueError("Invalid or missing target column")
            
        results = {}
        
        numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
        if target_col in numeric_cols:
            numeric_cols.remove(target_col)
            
        if not numeric_cols:
            raise ValueError("No numeric features to analyze.")

        if method == 'correlation':
            threshold = config.get('threshold', 0.1)
            correlations = df[numeric_cols].corrwith(df[target_col]).abs()
            selected_features = correlations[correlations > threshold].index.tolist()
            results = {
                'scores': correlations.to_dict(),
                'selected_features': selected_features
            }
        elif method == 'select_k_best':
            k = config.get('k', 5)
            score_func = f_classif if df[target_col].nunique() < 20 else f_regression
            
            X = df[numeric_cols].copy()
            y = df[target_col]
            X.fillna(X.median(), inplace=True)

            selector = SelectKBest(score_func=score_func, k=k)
            selector.fit(X, y)
            
            scores = dict(zip(numeric_cols, selector.scores_))
            selected_features = [numeric_cols[i] for i in selector.get_support(indices=True)]
            results = {'scores': scores, 'selected_features': selected_features}
        else:
            raise ValueError(f"Unsupported analysis method: {method}")
        return results

    def encode_features(self, df, encoding_config):
        """Apply feature encoding based on configuration"""
        encoded_df = df.copy()
        
        for column, encoding_type in encoding_config.items():
            if column not in df.columns:
                continue
                
            if encoding_type == 'onehot':
                # One-hot encoding
                dummies = pd.get_dummies(encoded_df[column], prefix=column)
                encoded_df = pd.concat([encoded_df.drop(column, axis=1), dummies], axis=1)
                
            elif encoding_type == 'label':
                # Label encoding
                le = LabelEncoder()
                encoded_df[column] = le.fit_transform(encoded_df[column].astype(str))
                self.encoders[column] = le
                
            elif encoding_type == 'ordinal':
                # Ordinal encoding (assumes ordered categories)
                unique_values = sorted(encoded_df[column].unique())
                ordinal_map = {val: idx for idx, val in enumerate(unique_values)}
                encoded_df[column] = encoded_df[column].map(ordinal_map)
        
        return encoded_df
    
    def scale_features(self, df, scaling_config):
        """Apply feature scaling based on configuration"""
        scaled_df = df.copy()
        
        for column, scaling_type in scaling_config.items():
            if column not in df.columns or df[column].dtype not in [np.number]:
                continue
                
            if scaling_type == 'standard':
                scaler = StandardScaler()
                scaled_df[column] = scaler.fit_transform(scaled_df[[column]])
                self.scalers[column] = scaler
                
            elif scaling_type == 'minmax':
                scaler = MinMaxScaler()
                scaled_df[column] = scaler.fit_transform(scaled_df[[column]])
                self.scalers[column] = scaler
                
            elif scaling_type == 'robust':
                from sklearn.preprocessing import RobustScaler
                scaler = RobustScaler()
                scaled_df[column] = scaler.fit_transform(scaled_df[[column]])
                self.scalers[column] = scaler
        
        return scaled_df
