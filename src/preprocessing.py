import pandas as pd
import os

from sklearn.model_selection import train_test_split
from imblearn.over_sampling import SMOTE


def load_data():

    current_dir = os.path.dirname(__file__)

    dataset_path = os.path.join(
        current_dir,
        '..',
        'dataset',
        'telco_customer_churn.csv'
    )

    df = pd.read_csv(dataset_path)

    print("\n===== INFORMASI DATASET =====")

    print(f"Jumlah Data : {df.shape[0]}")
    print(f"Jumlah Kolom : {df.shape[1]}")

    X = df.drop(['customerID', 'Churn'], axis=1)
    y = df['Churn']

    print(f"Jumlah Fitur : {X.shape[1]}")

    print("\nDistribusi Target Churn:")
    print(y.value_counts())

    return X, y


def split_data(X, y):

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y
    )

    print("\n===== SPLIT DATA =====")

    print(f"Jumlah Data Training : {X_train.shape[0]}")
    print(f"Jumlah Data Testing : {X_test.shape[0]}")

    print("\nDistribusi Training:")
    print(y_train.value_counts())

    print("\nDistribusi Testing:")
    print(y_test.value_counts())

    return X_train, X_test, y_train, y_test


def apply_smote(X_train, y_train):

    print("\n===== DISTRIBUSI SEBELUM SMOTE =====")
    print(y_train.value_counts())

    smote = SMOTE(random_state=42)

    X_train_smote, y_train_smote = smote.fit_resample(
        X_train,
        y_train
    )

    print("\n===== DISTRIBUSI SETELAH SMOTE =====")
    print(y_train_smote.value_counts())

    return X_train_smote, y_train_smote