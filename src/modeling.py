from sklearn.ensemble import RandomForestClassifier


def train_model(X_train, y_train):

    model = RandomForestClassifier(
        n_estimators=200,
        max_depth=10,
        min_samples_split=5,
        random_state=42,
        n_jobs=-1
    )

    model.fit(X_train, y_train)

    return model


def predict_model(model, X_test):

    predictions = model.predict(X_test)

    return predictions