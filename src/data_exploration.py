from pathlib import Path

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = PROJECT_ROOT / "data" / "top_regions_12_02.csv"
TABLES_DIR = PROJECT_ROOT / "results" / "tables"


def load_dataset() -> pd.DataFrame:
    return pd.read_csv(DATA_PATH, encoding="cp1251", sep=";")


def create_treatment(df: pd.DataFrame) -> pd.Series:
    asp_amount = pd.to_numeric(df["ASP_AMOUNT"], errors="coerce").fillna(0)
    return (asp_amount > 0).astype(int)


def main() -> None:
    TABLES_DIR.mkdir(parents=True, exist_ok=True)

    df = load_dataset()
    treatment = create_treatment(df)

    print("Dataset shape:", df.shape)
    print("\nColumns:")
    print(list(df.columns))

    print("\nMissing values by column:")
    missing_values = df.isna().sum().sort_values(ascending=False)
    print(missing_values)

    print("\nTreatment counts based on ASP_AMOUNT:")
    treatment_counts = treatment.value_counts().rename(index={0: "No ASP", 1: "Received ASP"})
    print(treatment_counts)

    summary_numeric = df.describe(include="number").T
    summary_all = df.describe(include="all").T
    missing_summary = pd.DataFrame(
        {
            "missing_count": missing_values,
            "missing_share": missing_values / len(df),
        }
    )

    summary_numeric.to_csv(TABLES_DIR / "numeric_summary.csv", encoding="utf-8-sig")
    summary_all.to_csv(TABLES_DIR / "overall_summary.csv", encoding="utf-8-sig")
    missing_summary.to_csv(TABLES_DIR / "missing_values.csv", encoding="utf-8-sig")
    treatment_counts.to_csv(
        TABLES_DIR / "treatment_counts.csv",
        header=["count"],
        encoding="utf-8-sig",
    )

    print(f"\nSaved summary tables to: {TABLES_DIR}")


if __name__ == "__main__":
    main()
