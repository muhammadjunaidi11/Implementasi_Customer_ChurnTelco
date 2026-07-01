from preprocessing import (
    load_data,
    split_data,
    apply_smote
)

from modeling import (
    train_model,
    predict_model
)

from evaluation import (
    evaluate_model,
    show_confusion_matrix
)

from feature_importance import (
    save_feature_importance
)


def main():

    print("===== CUSTOMER CHURN PREDICTION =====")

    X, y = load_data()

    print("\nDataset berhasil dimuat")

    X_train, X_test, y_train, y_test = split_data(X, y)

    print("Split data berhasil")

    X_train_smote, y_train_smote = apply_smote(
        X_train,
        y_train
    )

    print("SMOTE berhasil diterapkan")

    model = train_model(
        X_train_smote,
        y_train_smote
    )

    print("Model Random Forest berhasil dilatih")

    y_pred = predict_model(
        model,
        X_test
    )

    print("Prediksi berhasil dilakukan")

    evaluate_model(
        y_test,
        y_pred
    )

    show_confusion_matrix(
        y_test,
        y_pred
    )

    save_feature_importance(
        model,
        X
    )


if __name__ == "__main__":
    main()