import sqlite3
import pandas as pd

def init_db():
    conn = sqlite3.connect("user_titles.db")
    c = conn.cursor()
    c.execute('''
        CREATE TABLE IF NOT EXISTS user_titles (
            title TEXT PRIMARY KEY,
            description TEXT,
            genre TEXT
        )
    ''')
    conn.commit()
    conn.close()

def search_title(df, title):
    match = df[df['title'].str.lower() == title.lower()]
    if not match.empty:
        return match

    # If not found in CSV, check in SQLite
    conn = sqlite3.connect("user_titles.db")
    c = conn.cursor()
    c.execute("SELECT * FROM user_titles WHERE LOWER(title) = ?", (title.lower(),))
    row = c.fetchone()
    conn.close()
    
    if row:
        return pd.DataFrame([{
            "title": row[0],
            "description": row[1],
            "listed_in": row[2]  # genre
        }])
    return None

def add_user_title(title, description, genre):
    conn = sqlite3.connect("user_titles.db")
    c = conn.cursor()
    c.execute("INSERT OR IGNORE INTO user_titles (title, description, genre) VALUES (?, ?, ?)",
              (title, description, genre))
    conn.commit()
    conn.close()
