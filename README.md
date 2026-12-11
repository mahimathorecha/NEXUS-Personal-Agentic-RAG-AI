# NEXUS — Local Emotion Analysis with Agentic RAG

NEXUS is a local Streamlit app that interprets emotions in short text and answers questions about a dataset of 39,908 tweets. Its agent can search for examples, calculate emotion counts, or ask the user to provide a tweet.

## First-time setup on Windows

This project was developed with Python 3.13.7 and Ollama. From the project folder, run these commands in PowerShell.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

Start Ollama and download the two models used by NEXUS.

```powershell
ollama pull nomic-embed-text
ollama pull qwen3:1.7b
```

Download the dataset linked below and extract `tweet_emotions.csv` into the `data` folder. Then prepare the data and build the search index.

```powershell
python src\prepare_data.py
python src\index_tweets.py
```

The initial indexing run processes 39,908 tweets and can take a while. Once it finishes, follow the **Try it** section to launch the app.

## Try it

With Ollama running and the project’s tweet index built, run these commands from the project folder in PowerShell.

```powershell
.\.venv\Scripts\Activate.ps1
python -m streamlit run src\app.py
```

In the app, try either input:

- `Which emotion is most common in the dataset?`
- `I finally finished my project and feel so relieved.`

## How it works

For an emotion-count question, NEXUS calculates the answer from the cleaned dataset. For a tweet, it uses `nomic-embed-text` and ChromaDB to retrieve five similar examples. Qwen (`qwen3:1.7b`) predicts the emotion from the user's text, then checks the retrieved examples for supporting evidence.

## Evaluation

The most common dataset label is **neutral**, with **8,616 tweets**. A separate classifier baseline achieved **27.19% accuracy** and **0.2044 macro F1** on 7,982 test tweets.

In a two-case evidence test, NEXUS identified relief in both runs. It selected a relevant example in one run and a tweet that only shared the topic in the other. See [the evidence test](evaluation/evidence_test.md).

## Dataset

[Kaggle emotion prediction dataset](https://www.kaggle.com/datasets/emirhanai/emotion-prediction-with-semi-supervised-learning)