import sys
import os

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
import matplotlib.pyplot as plt
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
import seaborn as sns
from sklearn.preprocessing import PowerTransformer, RobustScaler
from sklearn.impute import SimpleImputer
from category_encoders import CatBoostEncoder
from xgboost import XGBClassifier
import numpy as np
from sklearn.model_selection import RandomizedSearchCV
import scipy.stats as stats
from scipy.stats import randint, uniform
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, confusion_matrix, classification_report
import joblib



def main():
    df = pd.read_parquet(r"C:\Users\user\Desktop\my-project\backend\data\processed\multisim_dataset.parquet")
    df=df.set_index("telephone_number")
    ob_to_num = ['age', 'age_dev', 'dev_num', 'is_dualsim', 'is_featurephone', 'is_smartphone']
    for col in ob_to_num:
        df[col] = pd.to_numeric(df[col])
    df.loc[df['age'] == 1941, 'age'] = 2025 - 1941
    df = df.drop("is_featurephone", axis=1)

    X = df.drop('target', axis=1)
    y = df['target']

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    exclude_cols = ['is_dualsim', 'is_smartphone']
    numeric_features = X.select_dtypes(include='number').columns.difference(exclude_cols)
    numeric_transformer = Pipeline([
        ("imputer", SimpleImputer(strategy='mean')),
        ("yeo", PowerTransformer(method='yeo-johnson')),
        ("scaler", RobustScaler())
    ])

    categorical_features = X.select_dtypes(include='object').columns
    few_null_cols = ['dev_man', 'device_os_name', 'region']
    many_null_cols = ['simcard_type']

    few_null_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy='most_frequent')),
        ("catboost_enc", CatBoostEncoder())
    ])

    many_null_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy='constant', fill_value='Unknown')),
        ("catboost_enc", CatBoostEncoder())
    ])

    preprocessor = ColumnTransformer([
        ("num", numeric_transformer, numeric_features),
        ("few_null", few_null_pipeline, few_null_cols),
        ("many_null", many_null_pipeline, many_null_cols),
    ])

 
    model_pipeline = Pipeline([
        ("preprocessing", preprocessor),
        ("classifier", XGBClassifier(
            use_label_encoder=False,
            eval_metric='logloss',
            reg_alpha=0.5,
            reg_lambda=1.0
        ))
    ])

    from scipy.stats import randint, uniform
    param_dist = {
        'classifier__n_estimators': randint(50, 200),
        'classifier__max_depth': randint(3, 8),
        'classifier__learning_rate': uniform(0.01, 0.2),
        'classifier__reg_alpha': uniform(0.0, 1.0),
        'classifier__reg_lambda': uniform(0.0, 1.0)
    }

    random_search = RandomizedSearchCV(
        model_pipeline,
        param_distributions=param_dist,
        n_iter=50,
        scoring='accuracy',
        cv=3,
        verbose=2,
        n_jobs=-1,
        random_state=42
    )


    random_search.fit(X_train, y_train)
    print("Best hyperparameters:", random_search.best_params_)
    print(f"Best CV accuracy: {random_search.best_score_:.4f}")


    y_pred = random_search.predict(X_test)
    y_scores = random_search.predict_proba(X_test)[:, 1]

    accuracy = accuracy_score(y_test, y_pred)
    precision = precision_score(y_test, y_pred)
    recall = recall_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred)
    roc_auc = roc_auc_score(y_test, y_scores)
    conf_mat = confusion_matrix(y_test, y_pred)
    report = classification_report(y_test, y_pred)

    print(f"Accuracy: {accuracy:.3f}")
    print(f"Precision: {precision:.3f}")
    print(f"Recall: {recall:.3f}")
    print(f"F1 Score: {f1:.3f}")
    print(f"ROC AUC: {roc_auc:.3f}")
    print("Confusion Matrix:\n", conf_mat)
    print("\nClassification Report:\n", report)


    joblib.dump(random_search, "best_model.pkl")

        
if __name__ == "__main__":
    main()