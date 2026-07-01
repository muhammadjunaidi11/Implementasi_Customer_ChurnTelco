import pandas as pd
import matplotlib.pyplot as plt
import os


def save_feature_importance(model, X):

    importance_df = pd.DataFrame({
        'Feature': X.columns,
        'Importance': model.feature_importances_
    })

    importance_df = importance_df.sort_values(
        by='Importance',
        ascending=False
    )

    print("\n===== FEATURE IMPORTANCE =====")
    print(importance_df.head(10))

    output_folder = "../output"

    if not os.path.exists(output_folder):
        os.makedirs(output_folder)

    importance_df.to_csv(
        f"{output_folder}/feature_importance.csv",
        index=False
    )

    plt.figure(figsize=(10, 6))

    top10 = importance_df.head(10)

    plt.barh(
        top10['Feature'],
        top10['Importance']
    )

    plt.xlabel("Importance Score")
    plt.ylabel("Feature")
    plt.title("Top 10 Feature Importance Random Forest")

    plt.tight_layout()

    plt.savefig(
        f"{output_folder}/feature_importance.png",
        dpi=300,
        bbox_inches='tight'
    )

    plt.show()

    print("\nFeature Importance berhasil disimpan!")

    return importance_df