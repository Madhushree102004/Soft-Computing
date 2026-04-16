import streamlit as st
import pandas as pd
from sqlalchemy import create_engine
import plotly.express as px
import os

st.set_page_config(page_title="Wikipedia NLP ETL", layout="wide")

# Database Configuration 
POSTGRES_USER = os.getenv("POSTGRES_USER", "wiki_user")
POSTGRES_PASSWORD = os.getenv("POSTGRES_PASSWORD", "wiki_password")
POSTGRES_HOST = os.getenv("POSTGRES_HOST", "localhost")
POSTGRES_PORT = os.getenv("POSTGRES_PORT", "5433")
POSTGRES_DB = os.getenv("POSTGRES_DB", "wiki_db")

DATABASE_URL = f"postgresql://{POSTGRES_USER}:{POSTGRES_PASSWORD}@{POSTGRES_HOST}:{POSTGRES_PORT}/{POSTGRES_DB}"

@st.cache_resource
def get_engine():
    return create_engine(DATABASE_URL)

engine = get_engine()

# UI Building
st.title("🌐 Multilingual Wikipedia Language API")
st.markdown("This dashboard visualizes our background **ETL (Extract, Transform, Load)** Data Engineering architecture, running purely powered by **PostgreSQL** and Python **Natural Language Processing (NLP)**.")
st.divider()

# Fetch Master Topics
try:
    topics_df = pd.read_sql("SELECT * FROM topics", engine)
except Exception as e:
    st.error(f"Cannot connect to PostgreSQL Database. Make sure Docker container is running! Error: {e}")
    st.stop()

if topics_df.empty:
    st.warning("No data found in the database. Run `python main.py` in your terminal first to start the background engine!")
    st.stop()

selected_topic = st.selectbox("Select Analyzed Topic", topics_df['name'])
topic_id = topics_df[topics_df['name'] == selected_topic]['id'].iloc[0]

# --- LOAD ETL METRICS ---
st.subheader("📊 Corpus Statistics")
articles_df = pd.read_sql(f"SELECT * FROM articles WHERE topic_id = {topic_id}", engine)
similarity_df = pd.read_sql(f"SELECT * FROM similarity_scores WHERE topic_id = {topic_id}", engine)

if articles_df.empty:
    st.info("No articles extracted for this topic.")
else:
    col1, col2, col3 = st.columns(3)
    col1.metric("Languages Extracted", len(articles_df['language'].unique()))
    col2.metric("Total Words Scraped", articles_df['word_count'].sum())
    top_lang = articles_df.loc[articles_df['word_count'].idxmax()]
    col3.metric("Richest Language Document", top_lang['language'], f"{top_lang['word_count']} words")

    # Data Charts 
    st.divider()
    col_chart1, col_chart2 = st.columns(2)
    
    with col_chart1:
        fig = px.bar(articles_df, x='language', y='word_count', 
                     title="Data Volume (Word Count) by Language",
                     labels={'word_count': 'Total Words', 'language': 'Language ID'},
                     color='language', color_discrete_sequence=px.colors.qualitative.Pastel)
        st.plotly_chart(fig, use_container_width=True)
        
    with col_chart2:
        if not similarity_df.empty:
            sim_display = similarity_df[['lang_1', 'lang_2', 'score']].copy()
            matrix = sim_display.pivot(index='lang_1', columns='lang_2', values='score').fillna(1.0)
            
            sim_fig = px.imshow(matrix, text_auto=True, color_continuous_scale='Blues',
                                title="TF-IDF NLP Semantic Similarity Matrix")
            st.plotly_chart(sim_fig, use_container_width=True)
        else:
            st.info("Not enough successful extractions to calculate cross-lingual similarity matrix.")

    # Data Table View 
    st.subheader("📚 Extracted Relational Database Table")
    st.markdown("Here is the raw data schema pushed from our Python extraction pipelines into Postgres:")
    display_df = articles_df[['id', 'language', 'title', 'word_count', 'summary_length', 'url']].copy()
    st.dataframe(display_df, use_container_width=True, hide_index=True)
