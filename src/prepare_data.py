from pathlib import Path
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
INPUT_FILE = PROJECT_ROOT / "data" / "tweet_emotions.csv"
OUTPUT_DIR = PROJECT_ROOT / "data" / "processed"
OUTPUT_FILE = OUTPUT_DIR / "clean_tweets.csv"

df = pd.read_csv(INPUT_FILE)

required_columns = {"tweet_id", "sentiment", "content"}
missing_columns = required_columns - set(df.columns)

if missing_columns:
    raise ValueError(f"Missing required columns: {missing_columns}")

df = df[["tweet_id", "sentiment", "content"]].copy()
df["sentiment"] = df["sentiment"].fillna("").astype(str).str.strip().str.lower()
df["content"] = (
    df["content"]
    .fillna("")
    .astype(str)
    .str.replace(r"\s+", " ", regex=True)
    .str.strip()
)

rows_before = len(df)

df = df[(df["content"] != "") & (df["sentiment"] != "")]
df = df.drop_duplicates(subset=["content", "sentiment"])

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
df.to_csv(OUTPUT_FILE, index=False, encoding="utf-8")

print(f"Rows before cleaning: {rows_before:,}")
print(f"Rows after cleaning:  {len(df):,}")
print(f"Rows removed:         {rows_before - len(df):,}")
print(f"\nSentiment counts:\n{df['sentiment'].value_counts().to_string()}")
print(f"\nSaved clean dataset to: {OUTPUT_FILE}")