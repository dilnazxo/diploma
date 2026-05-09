from pathlib import Path

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
INPUT_PATH = PROJECT_ROOT / "data" / "top_regions_12_02.csv"
OUTPUT_PATH = PROJECT_ROOT / "data" / "processed" / "processed_dataset.csv"


NUMERIC_COLUMNS = [
    "FAMILY_CNT",
    "HEAD_AGE",
    "HEAD_INCOME",
    "AVG_INCOME_OPV",
    "DEBT_PASTDUE_VALUE",
    "ASP_AMOUNT",
    "IS_ABLE",
    "IS_WORKING",
]

CLEAN_COLUMNS = [
    "FAMILY_ID",
    "asp_received",
    "region_code",
    "vulnerability_level",
    "FAMILY_CNT",
    "HEAD_AGE",
    "HEAD_INCOME",
    "AVG_INCOME_OPV",
    "DEBT_PASTDUE_VALUE",
    "IS_ABLE",
    "IS_WORKING",
    "ASP_AMOUNT",
]


def load_dataset() -> pd.DataFrame:
    return pd.read_csv(INPUT_PATH, encoding="cp1251", sep=";")


def encode_vulnerability_level(series: pd.Series) -> pd.Series:
    first_letter = series.astype("string").str.strip().str[0].str.upper()
    mapping = {"A": 1, "А": 1, "B": 2, "В": 2, "C": 3, "С": 3, "D": 4, "Д": 4, "E": 5, "Е": 5}
    return first_letter.map(mapping)


def prepare_dataset(df: pd.DataFrame) -> pd.DataFrame:
    prepared = df.copy()

    asp_amount = pd.to_numeric(prepared["ASP_AMOUNT"], errors="coerce")
    prepared["asp_received"] = ((asp_amount.notna()) & (asp_amount > 0)).astype(int)

    prepared["vulnerability_level"] = encode_vulnerability_level(prepared["FAMILY_CATEGORY"])
    prepared["region_code"] = pd.Categorical(prepared["OBLAST"]).codes

    prepared["FAMILY_ID"] = pd.to_numeric(prepared["FAMILY_ID"], errors="coerce")
    for column in NUMERIC_COLUMNS:
        prepared[column] = pd.to_numeric(prepared[column], errors="coerce")

    clean_df = prepared[CLEAN_COLUMNS].copy()
    clean_df = clean_df.fillna(0)

    return clean_df


def main() -> None:
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)

    df = load_dataset()

    print("Original dataset shape:", df.shape)
    print("\nColumn names:")
    print(list(df.columns))

    clean_df = prepare_dataset(df)
    clean_df.to_csv(OUTPUT_PATH, index=False, encoding="utf-8-sig")

    print("\nTreatment counts:")
    print(clean_df["asp_received"].value_counts().sort_index())

    print("\nBasic summary statistics:")
    print(clean_df.describe().T)

    print(f"\nProcessed dataset shape: {clean_df.shape}")
    print(f"Saved processed dataset to: {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
