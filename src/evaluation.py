from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay
)

import matplotlib.pyplot as plt
import os


def evaluate_model(y_test, y_pred):

    accuracy = accuracy_score(y_test, y_pred)
    precision = precision_score(y_test, y_pred)
    recall = recall_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred)
    auc = roc_auc_score(y_test, y_pred)

    report = classification_report(y_test, y_pred)

    print("\n===== HASIL EVALUASI MODEL =====")

    print(f"\nAccuracy  : {accuracy:.4f}")
    print(f"Precision : {precision:.4f}")
    print(f"Recall    : {recall:.4f}")
    print(f"F1-Score  : {f1:.4f}")
    print(f"AUC Score : {auc:.4f}")

    print("\nClassification Report :")
    print(report)

    output_dir = os.path.join(
        os.path.dirname(__file__),
        '..',
        'output'
    )

    os.makedirs(output_dir, exist_ok=True)

    result_path = os.path.join(
        output_dir,
        'hasil_evaluasi.txt'
    )

    with open(result_path, 'w') as file:

        file.write("===== HASIL EVALUASI MODEL =====\n\n")

        file.write(f"Accuracy  : {accuracy:.4f}\n")
        file.write(f"Precision : {precision:.4f}\n")
        file.write(f"Recall    : {recall:.4f}\n")
        file.write(f"F1-Score  : {f1:.4f}\n")
        file.write(f"AUC Score : {auc:.4f}\n\n")

        file.write("Classification Report :\n\n")
        file.write(report)

    print("\nHasil evaluasi berhasil disimpan")


def show_confusion_matrix(y_test, y_pred):

    cm = confusion_matrix(y_test, y_pred)

    print("\nConfusion Matrix :")
    print(cm)

    disp = ConfusionMatrixDisplay(confusion_matrix=cm)

    disp.plot(cmap='Blues')

    plt.title('Confusion Matrix Random Forest')

    output_dir = os.path.join(
        os.path.dirname(__file__),
        '..',
        'output'
    )

    os.makedirs(output_dir, exist_ok=True)

    image_path = os.path.join(
        output_dir,
        'confusion_matrix.png'
    )

    plt.savefig(image_path)

    plt.show()

    print("\nConfusion matrix berhasil disimpan")