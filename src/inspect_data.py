"""Step 1: inspect the raw data before choosing any model."""

from .common import FEATURES, TARGET, load_data


def main() -> None:
    df = load_data()
    print("Rows, columns:", df.shape)
    print("\nInput column types:\n", df[FEATURES].dtypes.to_string())
    print("\nMissing values in chosen inputs:\n", df[FEATURES].isna().sum().to_string())
    print("\nFailure counts:\n", df[TARGET].value_counts().sort_index().to_string())
    print("\nFailure rate: {:.2%}".format(df[TARGET].mean()))
    print("\nFirst five input rows:\n", df[FEATURES].head().to_string(index=False))
    print("\nAll columns (notice IDs and failure-mode labels):\n", list(df.columns))


if __name__ == "__main__":
    main()
