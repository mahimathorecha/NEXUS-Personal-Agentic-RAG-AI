import json

import ollama
import pandas as pd

from search_tweets import PROJECT_ROOT, interpret_emotion, search_tweets


DATA_FILE = PROJECT_ROOT / "data" / "processed" / "clean_tweets.csv"
TOOLS = ["emotion_counts", "interpret_text", "clarify"]


def choose_tool(request):
    response = ollama.chat(
        model="qwen3:1.7b",
        format={
            "type": "object",
            "properties": {
                "tool": {"type": "string", "enum": TOOLS},
            },
            "required": ["tool"],
        },
        messages=[
            {
                "role": "system",
                "content": (
                    "Choose one tool. A user can paste a tweet or a personal "
                    "statement directly, without asking a question. Route it "
                    "to interpret_text. Use emotion_counts for questions about "
                    "how often labels occur in the dataset. Use clarify when "
                    "the request is unrelated or lacks the text needed for analysis."
                ),
            },
            {
                "role": "user",
                "content": "I barely slept before my first day at work.",
            },
            {
                "role": "assistant",
                "content": '{"tool":"interpret_text"}',
            },
            {
                "role": "user",
                "content": "How many tweets are labeled sadness?",
            },
            {
                "role": "assistant",
                "content": '{"tool":"emotion_counts"}',
            },
            {
                "role": "user",
                "content": "Can you analyze a tweet for me?",
            },
            {
                "role": "assistant",
                "content": '{"tool":"clarify"}',
            },
            {"role": "user", "content": request},
        ],
        options={"temperature": 0},
    )

    try:
        result = json.loads(response.message.content)
    except (TypeError, json.JSONDecodeError):
        return "clarify"

    if isinstance(result, dict) and result.get("tool") in TOOLS:
        return result["tool"]

    return "clarify"


def show_emotion_counts():
    labels = pd.read_csv(DATA_FILE, usecols=["sentiment"])["sentiment"]
    counts = labels.value_counts()

    if counts.empty:
        print("The dataset has no emotion labels to count.")
        return

    print(f"Most common: {counts.index[0]} ({counts.iloc[0]:,} tweets)")
    print(f"\nEmotion counts across {len(labels):,} tweets:")
    print(counts.to_string())


def analyze_tweet(tweet):
    print("\nSearching for similar tweets...", flush=True)
    matches = search_tweets(tweet)

    if not matches:
        print("No matching tweets were retrieved.")
        return

    print("Generating NEXUS interpretation...", flush=True)
    print(interpret_emotion(tweet, matches))


def main():
    request = input("Ask NEXUS: ").strip()
    if not request:
        print("Enter a tweet or a question about emotion counts.")
        return

    tool = choose_tool(request)
    print(f"\nTool selected: {tool}\n")

    if tool == "emotion_counts":
        show_emotion_counts()
    elif tool == "interpret_text":
        analyze_tweet(request)
    else:
        print("Paste the tweet you want me to interpret, or press Enter to finish.")
        tweet = input("Tweet: ").strip()
        if tweet:
            analyze_tweet(tweet)


if __name__ == "__main__":
    main()