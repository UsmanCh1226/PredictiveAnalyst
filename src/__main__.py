import pandas as pd
from sklearn.preprocessing import StandardScaler, OneHotEncoder, PolynomialFeatures
from sklearn.impute import SimpleImputer
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction import f_classif, SelectKBest
import numpy as np

# --- CONFIGURATION FOR FEATURE INTERACTION ---
# K: The number of top-performing interaction features to keep. 
# Start small (50) to limit the model's complexity and training time

K_INTERACTIONS_TO_KEEP = 50
INTERACTION_DEGREE = 2 # Only generate A * B (2-way interactions)

class DataPrep:
    """
    Handles automated feature engineering and preprocessing, including the 
    generation and selection of predictive interaction terms (Phase 2A).
    """

    def __init__(self, df, target_column):
        self.original_df = df.drop(columns=[target_column], errors="ignore")
        self.target = df[target_column]
        self.numerical_features = []
        self.categorical_features = []
        self.preprocessor = None # Build later
        
    def build_preprocessor(self):
        # Numerical pipeline
        numerical_pipeline = Pipeline(steps=[
            ('imputer', SimpleImputer(strategy='mean')),
            ('scaler', StandardScaler())
        ])

        # Categorical pipeline
        categorical_pipeline = Pipeline(steps=[
            ('imputer', SimpleImputer(strategy='most_frequent')),
            ('onehot', OneHotEncoder(handle_unknown='ignore'))
        ])

        # Combine pipelines
        self.preprocessor = ColumnTransformer(
            transformers=[
                ('num', numerical_pipeline, self.numerical_features),
                ('cat', categorical_pipeline, self.categorical_features)
            ]
        )

    def build_pipeline(self):
        if self.preprocessor is None:
            self.build_preprocessor()

        # Full pipeline with interaction features and feature selection
        self.pipeline = Pipeline(steps=[
            ('preprocessor', self.preprocessor),
            ('interactions', PolynomialFeatures(degree=INTERACTION_DEGREE, interaction_only=True, include_bias=False)),
            ('feature_selection', SelectKBest(score_func=f_classif, k=K_INTERACTIONS_TO_KEEP))
        ])

    def fit_transform(self, X, y):
        if self.pipeline is None:
            self.build_pipeline()
        return self.pipeline.fit_transform(X, y)

    def transform(self, X):
        if self.pipeline is None:
            raise RuntimeError("Pipeline has not been fitted yet.")
        return self.pipeline.transform(X)
