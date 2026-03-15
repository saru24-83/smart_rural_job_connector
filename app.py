import streamlit as st
import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.metrics.pairwise import cosine_similarity

st.title("Smart Rural Job Connector")

st.write("Find jobs based on your skills")

# load jobs
jobs = pd.read_csv("jobs.csv")

skills_input = st.text_input("Enter your skills")

if st.button("Find Jobs"):

    if skills_input:

        data = jobs["skills"].tolist()
        data.append(skills_input)

        cv = CountVectorizer()
        vectors = cv.fit_transform(data)

        similarity = cosine_similarity(vectors)

        scores = similarity[-1][:-1]

        jobs["match"] = scores

        result = jobs.sort_values(by="match", ascending=False)

        st.subheader("Recommended Jobs")
        st.write(result[["job","match"]].head(3))