
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

# ---------- CONFIG ----------
# Use the bundled Iris CSV by default. Replace with your own path if you like.
DATA_PATH = Path(__file__).with_name("iris.csv")

def load_data(path: Path) -> pd.DataFrame:
    try:
        df = pd.read_csv(path)
        return df
    except FileNotFoundError:
        raise SystemExit(f"Could not find CSV at {path}. Put your CSV next to this file or update DATA_PATH.")

def main():
    # 1) Load
    df = load_data(DATA_PATH)
    print("✅ Loaded data shape:", df.shape)

    # 2) Inspect
    print("\n--- HEAD ---")
    print(df.head())

    print("\n--- INFO ---")
    print(df.info())

    print("\n--- Missing values per column ---")
    print(df.isnull().sum())

    # 3) Clean (simple example: fill numeric NaNs with the column mean)
    num_cols = df.select_dtypes("number").columns
    df[num_cols] = df[num_cols].fillna(df[num_cols].mean(numeric_only=True))

    # 4) Basic stats
    print("\n--- DESCRIBE (numeric) ---")
    print(df.describe())

    # 5) Grouping example (mean by category)
    if "species" in df.columns:
        grouped_means = df.groupby("species")[list(num_cols)].mean()
        print("\n--- Mean of numeric columns by species ---")
        print(grouped_means)
    else:
        print("\n(No 'species' column found; skipping group-by example.)")

    # 6) Visualizations
    plots_dir = Path(__file__).with_name("plots")
    plots_dir.mkdir(exist_ok=True)

    # Line: show the first 50 sepal_length values as a simple line trend
    if "sepal_length" in df.columns:
        plt.figure()
        df["sepal_length"].head(50).plot(kind="line", title="Line: First 50 sepal_length values")
        plt.xlabel("Row index")
        plt.ylabel("sepal_length")
        plt.tight_layout()
        line_path = plots_dir / "line_sepal_length.png"
        plt.savefig(line_path, dpi=120)
        plt.show()
        print(f"Saved: {line_path}")

    # Bar: mean petal_length by species (if available)
    if {"species", "petal_length"}.issubset(df.columns):
        plt.figure()
        df.groupby("species")["petal_length"].mean().plot(kind="bar", title="Bar: Mean petal_length by species")
        plt.xlabel("species")
        plt.ylabel("mean petal_length")
        plt.tight_layout()
        bar_path = plots_dir / "bar_mean_petal_length_by_species.png"
        plt.savefig(bar_path, dpi=120)
        plt.show()
        print(f"Saved: {bar_path}")

    # Histogram: distribution of sepal_width
    if "sepal_width" in df.columns:
        plt.figure()
        df["sepal_width"].plot(kind="hist", bins=20, title="Histogram: sepal_width")
        plt.xlabel("sepal_width")
        plt.tight_layout()
        hist_path = plots_dir / "hist_sepal_width.png"
        plt.savefig(hist_path, dpi=120)
        plt.show()
        print(f"Saved: {hist_path}")

    # Scatter: sepal_length vs petal_length, with a basic legend by species if present
    if {"sepal_length", "petal_length"}.issubset(df.columns):
        plt.figure()
        if "species" in df.columns:
            for species, sub in df.groupby("species"):
                plt.scatter(sub["sepal_length"], sub["petal_length"], label=str(species), s=20)
            plt.legend(title="species")
        else:
            plt.scatter(df["sepal_length"], df["petal_length"], s=20)
        plt.title("Scatter: sepal_length vs petal_length")
        plt.xlabel("sepal_length")
        plt.ylabel("petal_length")
        plt.tight_layout()
        sc_path = plots_dir / "scatter_sepal_vs_petal_length.png"
        plt.savefig(sc_path, dpi=120)
        plt.show()
        print(f"Saved: {sc_path}")

    # 7) Findings (print a couple of quick observations)
    if {"species", "petal_length"}.issubset(df.columns):
        means = df.groupby("species")["petal_length"].mean().sort_values()
        print("\nObservation: Mean petal_length by species (ascending):")
        print(means)
        print("Note: In the classic Iris dataset, setosa tends to have shorter petals than versicolor and virginica.")

if __name__ == "__main__":
    main()
