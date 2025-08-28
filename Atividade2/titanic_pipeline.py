import re
import pandas as pd
from pathlib import Path

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, roc_auc_score, classification_report

CSV_PATH = r"c:\Users\thiag\OneDrive\Desktop\2025-2 facu\Integencia computacional\Atividade2\train.csv"
df = pd.read_csv(CSV_PATH)

print("\n=== INFO ===")
print(df.info())
print("\n=== AUSÊNCIAS ===")
print(df.isna().sum())
print("\n=== TAXA DE SOBREVIVÊNCIA POR SEXO ===")
print(df.pivot_table(values='Survived', index='Sex', aggfunc='mean'))

df['Title'] = df['Name'].str.extract(r',\s*([^\.]+)\.', expand=False).str.strip()

title_counts = df['Title'].value_counts()
rare_titles = title_counts[title_counts < 10].index
df['Title'] = df['Title'].replace(rare_titles, 'Rare')

df['FamilySize'] = df['SibSp'] + df['Parch'] + 1
df['IsAlone'] = (df['FamilySize'] == 1).astype(int)

features = ['Pclass', 'Sex', 'Age', 'Fare', 'Embarked', 'Title', 'FamilySize', 'IsAlone']
target = 'Survived'

X = df[features].copy()
y = df[target].copy()

numeric_features = ['Age', 'Fare', 'FamilySize', 'IsAlone']
categorical_features = ['Pclass', 'Sex', 'Embarked', 'Title']  # Pclass como categórica ajuda

numeric_transformer = Pipeline(steps=[
    ('imputer', SimpleImputer(strategy='median')),
    ('scaler', StandardScaler())
])

categorical_transformer = Pipeline(steps=[
    ('imputer', SimpleImputer(strategy='most_frequent')),
    ('onehot', OneHotEncoder(handle_unknown='ignore'))
])

preprocess = ColumnTransformer(
    transformers=[
        ('num', numeric_transformer, numeric_features),
        ('cat', categorical_transformer, categorical_features)
    ]
)

X_train, X_val, y_train, y_val = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

model = Pipeline(steps=[
    ('preprocess', preprocess),
    ('clf', LogisticRegression(max_iter=1000))
])

model.fit(X_train, y_train)
pred = model.predict(X_val)
proba = model.predict_proba(X_val)[:, 1]

acc = accuracy_score(y_val, pred)
auc = roc_auc_score(y_val, proba)

print("\n=== RESULTADOS ===")
print(f"Acurácia: {acc:.4f}")
print(f"ROC AUC:  {auc:.4f}")
print("\n=== RELATÓRIO ===")
print(classification_report(y_val, pred))