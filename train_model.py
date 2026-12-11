from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

from ml.data import process_data
from ml.model import (
    compute_model_metrics,
    inference,
    load_model,
    performance_on_categorical_slice,
    save_model,
    train_model,
)


project_path = Path(__file__).resolve().parent
data_path = project_path / "data" / "census.csv"
data = pd.read_csv(data_path, skipinitialspace=True)
data.columns = data.columns.str.strip()

# Normalize whitespace in text values so category names and labels are consistent.
for column in data.select_dtypes(include="object").columns:
    data[column] = data[column].str.strip()

cat_features = [
    "workclass",
    "education",
    "marital-status",
    "occupation",
    "relationship",
    "race",
    "sex",
    "native-country",
]

train, test = train_test_split(
    data,
    test_size=0.2,
    random_state=42,
    stratify=data["salary"],
)

X_train, y_train, encoder, lb = process_data(
    train,
    categorical_features=cat_features,
    label="salary",
    training=True,
)

X_test, y_test, _, _ = process_data(
    test,
    categorical_features=cat_features,
    label="salary",
    training=False,
    encoder=encoder,
    lb=lb,
)

model = train_model(X_train, y_train)
model_path = project_path / "model" / "model.pkl"
encoder_path = project_path / "model" / "encoder.pkl"
save_model(model, model_path)
save_model(encoder, encoder_path)

model = load_model(model_path)
preds = inference(model, X_test)
precision, recall, f1 = compute_model_metrics(y_test, preds)
print(
    f"Precision: {precision:.4f} | Recall: {recall:.4f} | F1: {f1:.4f}"
)

slice_output_path = project_path / "slice_output.txt"
with slice_output_path.open("w", encoding="utf-8") as output_file:
    for column in cat_features:
        for slice_value in sorted(test[column].dropna().unique(), key=str):
            count = test[test[column] == slice_value].shape[0]
            precision, recall, f1 = performance_on_categorical_slice(
                data=test,
                column_name=column,
                slice_value=slice_value,
                categorical_features=cat_features,
                label="salary",
                encoder=encoder,
                lb=lb,
                model=model,
            )
            print(
                f"{column}: {slice_value}, Count: {count:,}",
                file=output_file,
            )
            print(
                f"Precision: {precision:.4f} | Recall: {recall:.4f} "
                f"| F1: {f1:.4f}",
                file=output_file,
            )

print(f"Slice metrics saved to {slice_output_path}")
