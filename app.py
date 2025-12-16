from flask import Flask, request, render_template, session
import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.metrics.pairwise import cosine_similarity

app = Flask(__name__)
app.secret_key = "recommender_secret_key"

# Load data
movies = pd.read_csv("movies.csv")

# Preprocess: combine genres and keywords
movies["combo"] = movies["genres"].fillna("") + " " + movies["keywords"].fillna("")

# Vectorize
cv = CountVectorizer(tokenizer=lambda x: x.split("|") if "|" in x else x.split(), stop_words="english")
matrix = cv.fit_transform(movies["combo"])

# Cosine similarity
cos_sim = cosine_similarity(matrix)

def recommend(title, top_n=5):
    # Match case-insensitively
    idx_list = movies.index[movies["title"].str.lower() == title.lower()].tolist()
    if not idx_list:
        return []
    idx = idx_list[0]
    scores = list(enumerate(cos_sim[idx]))
    scores = sorted(scores, key=lambda x: x[1], reverse=True)[1:top_n+1]
    recs = []
    for i, s in scores:
        recs.append({
            "title": movies.iloc[i]["title"],
            "genres": movies.iloc[i]["genres"],
            "score": round(float(s)*100, 2),
            # Placeholder poster (could integrate TMDb API later)
            "poster": "https://via.placeholder.com/100x150.png?text=Poster"
        })
    return recs

@app.route("/", methods=["GET"])
def home():
    return render_template("recommender_index.html", history=session.get("history", []))

@app.route("/search", methods=["POST"])
def search():
    title = request.form.get("title", "").strip()
    if not title:
        return render_template("recommender_index.html", error="Enter a movie title.", history=session.get("history", []))

    recs = recommend(title, top_n=5)
    if not recs:
        return render_template("recommender_index.html", error=f'No match for "{title}". Try another.', history=session.get("history", []))

    # History
    history = session.get("history", [])
    history.insert(0, {"query": title, "count": len(recs)})
    session["history"] = history[:5]

    return render_template("recommender_index.html", query=title, recs=recs, history=session["history"])

@app.route("/about")
def about():
    return """
    <h2 style='color:#e0e0e0;background:#121212;padding:20px;'>About</h2>
    <p style='color:#cfcfcf;background:#121212;padding:0 20px 20px;'>Content-based recommender using genres + keywords and cosine similarity.</p>
    """

if __name__ == "__main__":
    app.run(debug=True)
    