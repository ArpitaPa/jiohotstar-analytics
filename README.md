<div align="center">

# 🎬 JioHotstar Analytics Dashboard
### SDP X8 — Software Development Project

![Python](https://img.shields.io/badge/Python-3.9+-blue?style=for-the-badge&logo=python&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white)
![TensorFlow](https://img.shields.io/badge/TensorFlow-FF6F00?style=for-the-badge&logo=tensorflow&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-F7931E?style=for-the-badge&logo=scikit-learn&logoColor=white)

A full-stack data analytics web application built with Streamlit that provides intelligent insights into JioHotstar's content library — including forecasting, recommendations, network analysis, and sentiment analysis.

</div>

---

## ✨ Features

| Module | Description | Tech Used |
|--------|-------------|-----------|
| 📈 **Content Trends** | Visualizes yearly content growth and forecasts future releases | CNN-LSTM, ARIMA, TensorFlow |
| 🎭 **Similar Titles** | Recommends similar movies/shows based on description similarity | TF-IDF, Cosine Similarity |
| 🔗 **Collaboration Network** | Maps actor-director collaboration graphs interactively | NetworkX, Matplotlib |
| 🗣️ **Sentiment Analysis** | Analyzes audience reviews for positive/negative/neutral sentiment | TextBlob, Seaborn |

---

## 🚀 Getting Started

### Prerequisites
- Python 3.9 or higher
- pip

### 1. Clone the Repository

```bash
git clone https://github.com/YOUR_USERNAME/jiohotstar-analytics.git
cd jiohotstar-analytics
```

### 2. Install Dependencies

```bash
pip install -r requirements.txt
```

> ⚠️ TensorFlow and PyTorch are heavy packages. Install may take a few minutes.

### 3. Set Up Environment Variables

```bash
cp .env.example .env
```

Open `.env` and add your TMDb API key:
```
TMDB_API_KEY=your_key_here
```

> Get a free TMDb API key at: https://www.themoviedb.org/settings/api

### 4. Run the App

```bash
streamlit run main.py
```

Open your browser at `http://localhost:8501`

---

## 📁 Project Structure

```
jiohotstar-analytics/
├── main.py                      # Main Streamlit application
├── utils.py                     # Database helper functions
├── requirements.txt             # Python dependencies
├── cleaned_hotstar_data.csv     # Cleaned JioHotstar dataset (1450 titles)
├── disney_plus_titles.csv       # Raw Disney+ dataset
├── user_titles.db               # SQLite DB for user-added titles
├── .env.example                 # Environment variable template
├── .gitignore
└── notebooks/
    ├── EDA.ipynb                # Exploratory Data Analysis
    ├── Clean_hotstar.ipynb      # Data cleaning steps
    ├── collaboration_graph.ipynb
    ├── content_trends.ipynb
    ├── sentiments.ipynb
    └── Similar_titles.ipynb
```

---

## 🧠 How It Works

### 📈 Content Trend Forecasting
- Loads and visualizes yearly content additions by type (Movie/TV Show)
- Trains a **CNN-LSTM** deep learning model on historical release data to forecast next 5 years
- Also runs **ARIMA(2,1,2)** as a classical statistical comparison

### 🎭 Similar Title Recommendation
- Converts title descriptions into TF-IDF vectors
- Finds top-5 most similar titles using cosine similarity
- If a title is missing, users can add it — validated against the **TMDb API** using fuzzy matching (≥90% match required)

### 🔗 Collaboration Network
- Builds a graph where directors and actors are nodes
- Edges represent co-appearances in the same title
- Visualized using NetworkX's spring layout

### 🗣️ Sentiment Analysis
- Accepts raw review text (one review per line)
- Uses **TextBlob** to compute sentiment polarity
- Classifies each review as Positive / Negative / Neutral and plots the distribution

---

## 📊 Dataset

- **Source**: JioHotstar / Disney+ Hotstar content catalog
- **Size**: ~1,450 cleaned records
- **Fields**: title, type, director, cast, country, date_added, release_year, rating, duration, genre, description

---

## 🛠️ Tech Stack

- **Frontend**: Streamlit
- **ML/DL**: TensorFlow (CNN-LSTM), scikit-learn (TF-IDF, cosine similarity)
- **Statistics**: statsmodels (ARIMA)
- **NLP**: TextBlob, scikit-learn
- **Graph Analysis**: NetworkX
- **Data**: pandas, numpy
- **Visualization**: Matplotlib, Seaborn
- **Database**: SQLite
- **External API**: TMDb API (title validation)



