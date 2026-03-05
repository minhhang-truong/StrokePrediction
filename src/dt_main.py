from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import classification_report, confusion_matrix, fbeta_score, make_scorer
from sklearn.model_selection import RepeatedStratifiedKFold, train_test_split
from imblearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.tree import DecisionTreeClassifier
from imblearn.under_sampling import RandomUnderSampler
import numpy as np
import pandas as pd

class OutlierRemover(BaseEstimator, TransformerMixin):
    def __init__(self, factor = 1.5):
        self.factor = factor
        self.lower_bounds = None
        self.upper_bounds = None

    def fit(self, X, y=None):
        # Compute percentile bounds for each column
        q1 = np.percentile(X, 25, axis=0)
        q3 = np.percentile(X, 75, axis=0)
        iqr = q3 - q1
        self.lower_bounds = q1 - self.factor * iqr
        self.upper_bounds = q3 + self.factor * iqr

        return self

    def transform(self, X):
        # Clip values outside the percentile bounds
        return np.clip(X, self.lower_bounds, self.upper_bounds)
    
if __name__ == "__main__":
    num_folds = 5
    seed = 2
    categorical_columns = []
    numerical_columns = []
    cv = RepeatedStratifiedKFold(n_splits=num_folds, n_repeats=10, random_state=seed)
    scoring = make_scorer(fbeta_score, beta=2)

    filepath = "/media/khanhtty/551473877464395A/stroke-prediction-AI/data/dataset.csv"
    data = pd.read_csv(filepath)
    
    X = data.drop(columns=['stroke', 'id'])
    y = data['stroke']
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, stratify=y, random_state=seed)
    
    # Get categorical and numerical columns
    n_uniques = X.nunique()
    categorical_columns = n_uniques[n_uniques < 10].index.tolist()
    numerical_columns = n_uniques[n_uniques >= 10].index.tolist()

    # Preprocessor for numerical and categorical features
    preprocessing = ('Preprocessing', ColumnTransformer([
        ('num', Pipeline([
            ('imputer', SimpleImputer(strategy='median')),  # Impute missing values with median
            ('outlier_remover', OutlierRemover(factor=1.5)),  # Remove outliers
        ]), numerical_columns),
        ('cat', Pipeline([
            ('onehot', OneHotEncoder(sparse_output=False, handle_unknown='ignore'))  # One-hot encoding
        ]), categorical_columns)
    ]))

    # Resampling
    resampling = ('RUS', RandomUnderSampler(sampling_strategy=0.7, random_state=seed))
    
    # Decision Tree Classifier
    cart = ('CART', DecisionTreeClassifier(criterion = 'gini', max_depth = 5,
             min_samples_leaf = 19, min_samples_split = 37, random_state = 42))

    # Implentation
    pipe = Pipeline([preprocessing, resampling, cart])
    pipe.fit(X_train, y_train)
    y_pred = pipe.predict(X_test)
    cm_test = (confusion_matrix(y_test, y_pred))
    print("\nConfusion Matrix:")
    print(pd.DataFrame(cm_test, index=['True No Stroke (0)', 'True Stroke (1)'],
                    columns=['Pred No Stroke (0)', 'Pred Stroke (1)']))
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred))

    f_beta_per_class = fbeta_score(y_test, y_pred, beta=2, average=None)
    print(f"F-beta score for each class: {f_beta_per_class}")

##