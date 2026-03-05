import pandas as pd
import numpy as np
from sklearn.utils import shuffle
from sklearn.pipeline import Pipeline
from sklearn.metrics import classification_report, f1_score, recall_score, precision_score, make_scorer, confusion_matrix, precision_recall_curve, fbeta_score, PrecisionRecallDisplay
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, MinMaxScaler
from sklearn.impute import SimpleImputer
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.svm import SVC
from imblearn.over_sampling import BorderlineSMOTE
from imblearn.pipeline import Pipeline as ImbPipeline
import matplotlib.pyplot as plt
import seaborn as sns
###

class OutlierRemover(BaseEstimator, TransformerMixin):
    def __init__(self, factor = 1.5):
        self.factor = factor
        self.lower_bounds = None
        self.upper_bounds = None

    def fit(self, X, y=None):
        q1 = np.percentile(X, 25, axis=0)
        q3 = np.percentile(X, 75, axis=0)
        iqr = q3 - q1
        self.lower_bounds = q1 - self.factor * iqr
        self.upper_bounds = q3 + self.factor * iqr
        return self

    def transform(self, X):
        return np.clip(X, self.lower_bounds, self.upper_bounds)

if __name__ == "__main__":
    np.random.seed(42)
    src_file = pd.read_csv('/media/khanhtty/551473877464395A/stroke-prediction-AI/data/dataset.csv')
    src_file = shuffle(src_file)

    X = src_file.drop(columns=['stroke', 'id'])
    y = src_file['stroke']

    n_uniques = X.nunique()

    categorical_columns = n_uniques[n_uniques < 10].index.tolist()
    numerical_columns = n_uniques[n_uniques >= 10].index.tolist()

    X_train_val, X_test, y_train_val, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y
    )

    preprocessor = ColumnTransformer(
        transformers=[
            ('num', Pipeline([
                ('imputer', SimpleImputer(strategy='median')),  # Impute missing values with median
                ('outlier_remover', OutlierRemover(factor=1.5)),  # Remove outliers
                ('scaler', MinMaxScaler())  # MinMax scaling
            ]), numerical_columns),
            ('cat', Pipeline([
                ('onehot', OneHotEncoder(sparse_output=False, handle_unknown='ignore'))  # One-hot encoding
            ]), categorical_columns)
        ])

    scoring = {
            'f2': make_scorer(fbeta_score, beta=2),
            'recall': make_scorer(recall_score),
            'precision': make_scorer(precision_score),
            'f1': make_scorer(f1_score)
        }

    final_model = SVC(kernel='linear', C=1, class_weight='balanced', probability=True)
    final_pipeline = ImbPipeline([
            ('preprocessor', preprocessor),
            ('BorderlineSMOTE', BorderlineSMOTE(random_state=42, sampling_strategy=0.4)),
            ('svc', final_model)
        ])

    final_pipeline.fit(X_train_val, y_train_val)
    y_pred = final_pipeline.predict(X_test)

    cm_test = confusion_matrix(y_test, y_pred)
    print("\nConfusion Matrix:")
    print(pd.DataFrame(cm_test, index=['True No Stroke (0)', 'True Stroke (1)'],
                    columns=['Pred No Stroke (0)', 'Pred Stroke (1)']))
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred))
    print(f"F2 score (β=2): {fbeta_score(np.array(y_test), y_pred, beta=2)}")
