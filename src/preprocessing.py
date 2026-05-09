from pathlib import Path

import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = PROJECT_ROOT / "data" / "top_regions_12_02.csv"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
OUTPUT_PATH = PROCESSED_DIR / "processed_dataset.csv"


def load_dataset() -> pd.DataFrame:
    return pd.read_csv(DATA_PATH, encoding="cp1251", sep=";")


def create_treatment(df: pd.DataFrame) -> pd.DataFrame:
    processed = df.copy()
    asp_amount = pd.to_numeric(processed["ASP_AMOUNT"], errors="coerce").fillna(0)
    processed["treatment"] = (asp_amount > 0).astype(int)
    return processed


def preprocess_dataset(df: pd.DataFrame) -> pd.DataFrame:
    df = create_treatment(df)

    categorical_columns = df.select_dtypes(include=["object"]).columns.tolist()
    numeric_columns = df.select_dtypes(exclude=["object"]).columns.tolist()

    numeric_data = df[numeric_columns].copy()
    fully_missing_numeric = numeric_data.columns[numeric_data.isna().all()].tolist()
    if fully_missing_numeric:
        numeric_data[fully_missing_numeric] = numeric_data[fully_missing_numeric].fillna(0)

    numeric_imputer = SimpleImputer(strategy="median")
    categorical_imputer = SimpleImputer(strategy="most_frequent")

    numeric_df = pd.DataFrame(
        numeric_imputer.fit_transform(numeric_data),
        columns=numeric_columns,
        index=df.index,
    )

    if categorical_columns:
        categorical_imputed = pd.DataFrame(
            categorical_imputer.fit_transform(df[categorical_columns]),
            columns=categorical_columns,
            index=df.index,
        )

        try:
            encoder = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
        except TypeError:
            encoder = OneHotEncoder(handle_unknown="ignore", sparse=False)
        encoded_array = encoder.fit_transform(categorical_imputed)
        encoded_columns = encoder.get_feature_names_out(categorical_columns)
        encoded_df = pd.DataFrame(encoded_array, columns=encoded_columns, index=df.index)

        processed_df = pd.concat([numeric_df, encoded_df], axis=1)
    else:
        processed_df = numeric_df

    return processed_df


def main() -> None:
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

    df = load_dataset()
    processed_df = preprocess_dataset(df)
    processed_df.to_csv(OUTPUT_PATH, index=False, encoding="utf-8-sig")

    print(f"Processed dataset shape: {processed_df.shape}")
    print(f"Saved processed dataset to: {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
