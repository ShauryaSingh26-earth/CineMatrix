# CineMatrix: Vector-Based Movie Recommendation Engine

**CineMatrix** transforms subjective movie tastes into geometry. Instead of relying on static genre tags or popularity metrics, the engine maps explicit user ratings across a 100-title catalog into a 100-dimensional vector space ($\mathbb{R}^{100}$). By computing inner dot products normalized by Euclidean $L_2$ norms, CineMatrix calculates exact cosine similarity angles to identify a user's closest "taste twin" and recommend unwatched films in real time.

---

## Core Features

* **100-Dimensional Taste Modeling:** Captures user preferences across a 100-movie benchmark catalog spanning 7 distinct genres.
* **Bias-Free Similarity Matching:** Uses Cosine Similarity to isolate proportional taste alignment rather than raw rating volume.
* **Interactive Multi-Stage Workflow:**
  * **Authentication & Profile Management:** Dark-mode sign-in flow with live editable account preferences.
  * **Visual Genre Filtering:** Interactive poster-backed genre cards to customize the rating subset.
  * **0–5 Star Rating Matrix:** Fast rating interface (`Unwatched (0)` through `5 Stars`) that constructs the live feature vector.
* **Global Catalog Index:** Continuous horizontal marquee showcasing movie posters, release years, and IMDb ratings.
* **Standalone Local Execution:** Lightweight Python backend paired with a single-file dark-mode frontend—no heavy external database setup required.

---

## Mathematical Architecture

CineMatrix models collaborative filtering as a geometric problem in $\mathbb{R}^{100}$:

### 1. Preference Vector Representation
Each user's taste profile is represented as a 100-dimensional vector $\mathbf{u} \in \mathbb{R}^{100}$, where each component $u_i \in \{0, 1, 2, 3, 4, 5\}$ corresponds to the rating assigned to movie $i$ ($0$ denotes an unwatched title):

$$\mathbf{u} = \begin{bmatrix} u_1 & u_2 & u_3 & \dots & u_{100} \end{bmatrix}^T$$

### 2. Inner Dot Product
To measure shared positive rating alignment between an active user $\mathbf{u}$ and a candidate profile $\mathbf{v}$, the engine computes their inner product:

$$\mathbf{u} \cdot \mathbf{v} = \sum_{i=1}^{100} u_i v_i$$

### 3. Euclidean ($L_2$) Norm
To prevent hyperactive users who rate dozens of movies from dominating similarity scores, each vector is normalized by its Euclidean magnitude:

$$\Vert{}\mathbf{u}\Vert{} = \sqrt{\sum_{i=1}^{100} u_i^2}$$

### 4. Cosine Similarity Metric
Combining all three components yields the cosine of the angle $\theta$ between two preference vectors:

$$\text{Cosine Similarity}(\mathbf{u}, \mathbf{v}) = \cos(\theta) = \frac{\mathbf{u} \cdot \mathbf{v}}{\Vert{}\mathbf{u}\Vert{} \Vert{}\mathbf{v}\Vert{}}$$

* $\cos(\theta) = 1$: Identical taste proportions ($0^\circ$ separation).
* $\cos(\theta) = 0$: Orthogonal vectors (no overlapping movie ratings).

---

## Dataset Breakdown (100 Benchmark Inputs)

The input vector is partitioned across 7 primary cinema categories:

| Genre | Index Range | Title Count | Sample Titles |
| :--- | :--- | :--- | :--- |
| **Sci-Fi** | `0 – 14` | 15 | *Dune: Part Two, Interstellar, Inception, The Matrix* |
| **Action** | `15 – 29` | 15 | *The Dark Knight, Avengers: Endgame (Encore), Spider-Man: Brand New Day* |
| **Drama** | `30 – 44` | 15 | *Oppenheimer, The Odyssey, The Shawshank Redemption, Parasite* |
| **Thriller** | `45 – 59` | 15 | *Se7en, The Prestige, Shutter Island, Memento* |
| **Animation** | `60 – 74` | 15 | *Big Hero 6, Spider-Man: Into the Spider-Verse, Spirited Away* |
| **Comedy** | `75 – 89` | 15 | *Superbad, The Hangover, 21 Jump Street, Groundhog Day* |
| **Horror** | `90 – 99` | 10 | *The Conjuring, Get Out, A Quiet Place, The Shining* |

---

## Tech Stack

* **Frontend:** HTML5, Tailwind CSS, Vanilla JavaScript (`Inter` typography, custom dark-mode UI)
* **Backend:** Python (Flask / FastAPI), NumPy (`numpy.dot`, `numpy.linalg.norm`)
* **Complexity:** $O(N)$ per candidate comparison where $N = 100$, enabling sub-millisecond similarity evaluation.

---

## Project Structure

```text
movie_project/
├── app.py                 # Python backend server & cosine similarity engine
├── templates/
│   └── index.html         # Single-file dark-mode dashboard & rating interface
└── README.md              # Project documentation
