"""CLI wrapper to generate the reproducible synthetic dataset."""

from pathlib import Path

from hiresense.data_gen.generator import generate_dataset

if __name__ == "__main__":
    summary = generate_dataset(Path("data/raw"), seed=42)
    print("Generated dataset:", summary)
