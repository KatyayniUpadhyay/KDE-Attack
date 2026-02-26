import os
import pandas as pd
import numpy as np

RAW_DIR = "data/raw"
OUTPUT_FILE = "data/sampled.csv"

SAMPLE_SIZE = 500000
CHUNK_SIZE = 100000

def clean_chunk(chunk):
    drop_cols = ["Flow ID", "Src IP", "Dst IP", "Timestamp"]
    chunk = chunk.drop(columns=[col for col in drop_cols if col in chunk.columns])

    chunk = chunk.replace([np.inf, -np.inf], np.nan)
    chunk = chunk.fillna(0)

    chunk["Label"] = chunk["Label"].apply(
        lambda x: 0 if str(x).lower() == "benign" else 1
    )

    return chunk


def build_sampled_dataset():
    csv_files = [
        os.path.join(RAW_DIR, f)
        for f in os.listdir(RAW_DIR)
        if f.endswith(".csv")
    ]

    print(f"Found {len(csv_files)} files")

    collected_chunks = []
    total_rows = 0

    for file in csv_files:
        print(f"Processing {file}")

        for chunk in pd.read_csv(
            file,
            chunksize=CHUNK_SIZE,
            on_bad_lines='skip',
            engine='python'
        ):
            chunk = clean_chunk(chunk)

            collected_chunks.append(chunk)
            total_rows += len(chunk)

            print("Rows collected:", total_rows, end="\r")

            if total_rows >= SAMPLE_SIZE:
                break

        if total_rows >= SAMPLE_SIZE:
            break

    df = pd.concat(collected_chunks, ignore_index=True)

    # Random shuffle + exact sample
    df = df.sample(n=SAMPLE_SIZE, random_state=42)

    print("\nFinal shape:", df.shape)
    print("Label distribution:")
    print(df["Label"].value_counts())

    df.to_csv(OUTPUT_FILE, index=False)
    print("Saved to:", OUTPUT_FILE)


if __name__ == "__main__":
    build_sampled_dataset()