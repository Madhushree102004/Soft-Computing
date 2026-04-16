import logging
import time
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from config import DATABASE_URL
from db.models import Base, Topic, Article, SimilarityScore
from pipeline.scraper import WikipediaScraper
from pipeline.processor import TextProcessor
from pipeline.alignment import Aligner
from pipeline.analyzer import DataAnalyzer

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

def get_db_session():
    engine = create_engine(DATABASE_URL)
    Base.metadata.create_all(engine) # Ensure tables exist
    Session = sessionmaker(bind=engine)
    return Session()

def run_pipeline(topic_name, languages):
    logging.info(f"Starting Multilingual Wikipedia Pipeline for topic: {topic_name}")
    
    session = get_db_session()
    
    # 0. Set up or get topic
    topic = session.query(Topic).filter_by(name=topic_name).first()
    if not topic:
        topic = Topic(name=topic_name)
        session.add(topic)
        session.commit()
        
    scraper = WikipediaScraper()
    processor = TextProcessor()
    aligner = Aligner(base_language='en')
    
    localized_titles = scraper.get_language_links(topic_name, base_lang='en')
    
    raw_articles = []
    
    # 1. Scraping Layer
    for lang in languages:
        native_topic = localized_titles.get(lang)
        if not native_topic:
            logging.warning(f"Skipping {lang}: Could not find native title for '{topic_name}'")
            continue
            
        logging.info(f"== Processing language: {lang} ==")
        raw_data = scraper.fetch_article(native_topic, lang)
        if raw_data:
            raw_articles.append(raw_data)
        time.sleep(1) # Be polite to Wikipedia
            
    if not raw_articles:
        logging.error("No articles were successfully fetched.")
        return
        
    # 2. Preprocessing & NLP
    processed_articles = []
    for raw in raw_articles:
        logging.info(f"Preprocessing article: {raw['language']}")
        processed = processor.process_article(raw)
        processed_articles.append(processed)
        
    # 3. Translation Layer (for cross-lingual alignment)
    for p in processed_articles:
        logging.info(f"Translating {p['language']} to English for alignment...")
        p['translated_text'] = aligner.translate_to_base(p['full_text'], p['language'])
        
    # 4. Storage to DB (Articles)
    db_articles = []
    for p in processed_articles:
        # Check if exists to update or insert
        article = session.query(Article).filter_by(topic_id=topic.id, language=p['language']).first()
        if not article:
            article = Article(topic_id=topic.id, language=p['language'])
            session.add(article)
            
        article.title = p['title']
        article.url = p['url']
        article.summary = p['summary']
        article.full_text = p['full_text']
        article.translated_text = p['translated_text']
        article.extracted_summary = p['extracted_summary']
        article.word_count = p['word_count']
        article.summary_length = p['summary_length']
        
        db_articles.append(article)
        
    session.commit() # Commit to get IDs
    logging.info("Saved articles to DB.")
    
    # Reload from DB into dictionaries for the aligner
    # (Aligner expects dictionaries or objects, we'll pass dicts mapping back to DB ids)
    alignment_inputs = []
    for art in db_articles:
        alignment_inputs.append({
            'db_id': art.id,
            'language': art.language,
            'translated_text': art.translated_text
        })
        
    # 5. Cross-Language Alignment & Similarity
    logging.info("Computing cross-language TF-IDF similarities...")
    similarities = aligner.calculate_similarity_matrix(alignment_inputs)
    
    # Clear old similarities for this topic to avoid duplication
    session.query(SimilarityScore).filter_by(topic_id=topic.id).delete()
    
    for sim in similarities:
        score_record = SimilarityScore(
            topic_id=topic.id,
            article_1_id=sim['article_1']['db_id'],
            article_2_id=sim['article_2']['db_id'],
            lang_1=sim['article_1']['language'],
            lang_2=sim['article_2']['language'],
            score=sim['score']
        )
        session.add(score_record)
        
    session.commit()
    logging.info("Saved similarity scores to DB.")
    
    # 6. Insights & Predictions
    logging.info("Generating analytical insights...")
    analyzer = DataAnalyzer(session)
    insights = analyzer.generate_insights(topic_name)
    analyzer.print_report(insights, topic_name)
    
    session.close()
    logging.info("Pipeline completed successfully!")

if __name__ == "__main__":
    # Choose multiple topics for robust extraction
    TOPICS = [
        "Artificial_intelligence",
        "Data_engineering",
        "Machine_learning"
    ]
    # en: English, fr: French, hi: Hindi, ta: Tamil
    LANGUAGES = ['en', 'fr', 'hi', 'ta']
    
    for topic in TOPICS:
        run_pipeline(topic, LANGUAGES)
        time.sleep(2)
