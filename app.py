from flask import Flask, render_template, request, jsonify
import numpy as np
import pandas as pd
import os

# Point Flask directly to current directory for HTML templates
app = Flask(__name__, template_folder='.')

# 1. Dataset Setup (100 Users x 100 Movies Matrix)
DATASET_FILE = "dataset.csv"

if not os.path.exists(DATASET_FILE):
    np.random.seed(42)
    # Generate random ratings matrix (0 = unrated/unwatched)
    ratings = np.random.choice([0, 1, 2, 3, 4, 5], size=(100, 100), p=[0.3, 0.1, 0.1, 0.15, 0.2, 0.15])
    df = pd.DataFrame(ratings, columns=[f"Movie_{i + 1}" for i in range(100)])
    df.to_csv(DATASET_FILE, index_label="User_ID")
else:
    df = pd.read_csv(DATASET_FILE, index_col="User_ID")

ratings_matrix = df.to_numpy()


# 2. Web Server Routes
@app.route('/')
def home():
    return render_template('index.html')


@app.route('/api/recommend', methods=['POST'])
def recommend():
    data = request.json
    user_ratings = np.array(data.get('user_vector', [0] * 100))

    # --- LINEAR ALGEBRA COMPUTATION ---
    # Combine target user vector with dataset matrix
    all_ratings = np.vstack([user_ratings, ratings_matrix])

    # Dot Product: R * R^T
    dot_products = np.dot(all_ratings, all_ratings.T)

    # L2 Norms (Vector Magnitudes ||A||)
    norms = np.linalg.norm(all_ratings, axis=1)
    norm_matrix = np.outer(norms, norms)
    norm_matrix[norm_matrix == 0] = 1e-10

    # Cosine Similarity Matrix: sim(A, B) = (A . B) / (||A|| * ||B||)
    similarity_matrix = dot_products / norm_matrix

    # Extract similarity scores against historical users (excluding row 0 which is self)
    user_similarities = similarity_matrix[0, 1:]
    best_match_idx = int(np.argmax(user_similarities))
    match_score = float(user_similarities[best_match_idx])

    return jsonify({
        "matched_user": f"User {best_match_idx + 1}",
        "similarity_score": round(match_score, 4),
        "best_match_idx": best_match_idx
    })


if __name__ == '__main__':
    print("🚀 Launching Movie Recommendation Web Server...")
    print("🌐 Open http://127.0.0.1:8080 in your browser!")
    # Port 8080 keeps it separate from your other project
    app.run(debug=True, port=8080)