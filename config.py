import os

# Database configuration
POSTGRES_USER = os.getenv("POSTGRES_USER", "wiki_user")
POSTGRES_PASSWORD = os.getenv("POSTGRES_PASSWORD", "wiki_password")
POSTGRES_HOST = os.getenv("POSTGRES_HOST", "localhost")
POSTGRES_PORT = os.getenv("POSTGRES_PORT", "5433")
POSTGRES_DB = os.getenv("POSTGRES_DB", "wiki_db")

DATABASE_URL = f"postgresql://{POSTGRES_USER}:{POSTGRES_PASSWORD}@{POSTGRES_HOST}:{POSTGRES_PORT}/{POSTGRES_DB}"
