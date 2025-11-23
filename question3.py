import os
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.metrics import roc_auc_score, accuracy_score, log_loss


def load_and_preprocess(csv_path):
    df = pd.read_csv(csv_path)
    df = df.dropna()
    df['Sexo'] = df['Sexo'].str.strip().str.lower().map({'hombre': 1, 'mujer': 0})
    y = df['Compra'].astype(int)
    X = df[['Sexo', 'Edad', 'Salario']].copy()
    scaler = StandardScaler()
    X[['Edad', 'Salario']] = scaler.fit_transform(X[['Edad', 'Salario']])
    return X.values, y.values


def run():
    base_dir = os.path.dirname(__file__)
    csv_path = os.path.join(base_dir, 'Compras-3.csv')
    X, y = load_and_preprocess(csv_path)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.3, random_state=42, stratify=y
    )

    # Question 3: SVM with polynomial kernel degree=3 (C=1.0)
    model = SVC(kernel='poly', degree=3, C=1.0, probability=True, random_state=42)
    model.fit(X_train, y_train)

    probs = model.predict_proba(X_test)[:, 1]
    preds = model.predict(X_test)

    auc = roc_auc_score(y_test, probs)
    acc = accuracy_score(y_test, preds)
    ll = log_loss(y_test, probs)

    print('Question 3 - SVM (Poly kernel, degree=3, C=1.0)')
    print(f'AUC: {auc:.4f}')
    print(f'Accuracy: {acc:.4f}')
    print(f'Log Loss: {ll:.4f}')


if __name__ == '__main__':
    run()
