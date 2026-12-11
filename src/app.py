import pandas as pd
import streamlit as st

from agent import DATA_FILE, choose_tool
from search_tweets import interpret_emotion, search_tweets


st.set_page_config(page_title="NEXUS")
st.title("NEXUS")
st.caption("Explore emotions in 39,908 tweets.")

with st.form("request_form"):
    request = st.text_area(
        "Enter a tweet or ask about emotion counts",
        placeholder="Which emotion is most common in the dataset?",
    )
    submitted = st.form_submit_button("Ask NEXUS")

if submitted:
    request = request.strip()
    if request:
        with st.spinner("Choosing a tool..."):
            tool = choose_tool(request)
        st.session_state["request"] = request
        st.session_state["tool"] = tool
    else:
        st.session_state.pop("tool", None)
        st.warning("Enter a tweet or a question first.")

tool = st.session_state.get("tool")
tweet = None

if tool == "emotion_counts":
    labels = pd.read_csv(DATA_FILE, usecols=["sentiment"])["sentiment"]
    counts = labels.value_counts().rename_axis("Emotion").rename("Tweets")
    st.subheader("Emotion counts")
    st.write(f"The most common label is **{counts.index[0]}** "
             f"with **{counts.iloc[0]:,} tweets**.")
    st.dataframe(counts)

elif tool == "interpret_text" and submitted:
    tweet = st.session_state["request"]

elif tool == "clarify":
    with st.form("followup_form"):
        followup = st.text_area("Paste the tweet you want NEXUS to interpret")
        if st.form_submit_button("Analyze tweet"):
            tweet = followup.strip()
            if not tweet:
                st.warning("Paste a tweet first.")

if tweet:
    with st.spinner("Finding similar tweets and writing an interpretation..."):
        matches = search_tweets(tweet)
        if matches:
            st.subheader("NEXUS interpretation")
            st.text(interpret_emotion(tweet, matches))

            with st.expander("View retrieved tweets"):
                for match in matches:
                    st.text(f"[{match['rank']}] {match['label']} · ID {match['tweet_id']}")
                    st.text(match["text"])
        else:
            st.info("No matching tweets were retrieved.")