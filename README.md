# 🎌 Anime Hit Predictor & Recommendation System

[![Live Demo - Streamlit](https://shields.io)](https://streamlit.app)
[![Python 3.10+](https://shields.io)](https://python.org)
[![Scikit-Learn](https://shields.io)](https://scikit-learn.org)
[![XGBoost](https://shields.io)](https://readthedocs.io)

An end-to-end Machine Learning web application built following the **CRISP-DM** methodology. This project combines a **Supervised Classification pipeline** (to predict whether an anime concept will become a Top-Tier Hit with a MyAnimeList score ≥ 7.5) with a **Metadata-Weighted Content-Based Recommendation System** (to discover similar titles).

🔗 **Live Web App:** [https://streamlit.app](https://streamlit.app)

---

## ✨ Key Features

1. **🔮 Hit Score Predictor (Supervised ML):**
   - Evaluates anime metadata (`type`, `source`, `rating`, `primary_studio`, `episodes`, `duration_min`) and text features (`genres`, `themes`, `demographics`, `synopsis`).
   - Built with a leakage-free `ColumnTransformer` + `TfidfVectorizer` pipeline serialized via `joblib`.
2. **🎬 Anime Recommender (Content-Based Filtering):**
   - Supports searching by **existing anime title** or **custom plot/vibe descriptions**.
   - Applies **3× metadata weighting** on genres/themes, genre-overlap boosting, and automatic SFW filtering for accurate, clean recommendations.

---

## 📊 Model Comparison & Evaluation

Three classification algorithms were trained and tuned on the **Top 15,000 Ranked Anime Dataset (updated through Oct 2025)** using an 80/20 stratified split, **5-Fold `StratifiedKFold` Cross-Validation**, and **`RandomizedSearchCV`** optimizing for **F1-Score** (due to class imbalance, where ~14% of titles score ≥ 7.5):

| Model                    | CV F1-Score | Test Accuracy | Test Precision | Test Recall | Test F1-Score | Test ROC-AUC |
| :----------------------- | :---------: | :-----------: | :------------: | :---------: | :-----------: | :----------: |
| **Random Forest (Best)** | **0.5415**  |    0.8507     |     0.4710     | **0.6667**  |  **0.5520**   |    0.8769    |
| **Logistic Regression**  |   0.5235    |    0.8237     |     0.4189     |   0.7174    |    0.5289     |    0.8754    |
| **XGBoost**              |   0.5011    |  **0.8950**   |   **0.7004**   |   0.4179    |    0.5234     |  **0.8844**  |

### Evaluation Curves & Confusion Matrix

![Model Evaluation Charts](model_evaluation_charts.png)

- **Why Random Forest was selected:** With `class_weight='balanced'`, Random Forest achieved the highest **Test F1-Score (0.5520)** and **Cross-Validation F1-Score (0.5415)**, successfully identifying **66.7%** of all actual hit anime while maintaining an **0.88 ROC-AUC**.

---

## 📁 Project Structure

```text
machineLearningFinal/
├── app.py                          # Streamlit web application (Predictor + Recommender)
├── anime_hit_classifier.joblib     # Serialized Random Forest + preprocessing pipeline
├── anime_catalog.parquet           # Cleaned 2025 anime catalog with cover poster URLs
├── model_evaluation_charts.png     # ROC Curve & Confusion Matrix comparison plot
├── requirements.txt                # Python dependencies
└── README.md                       # Project documentation
```

---

## 🚀 How to Run Locally

Follow these steps to run the application on your local machine:

### 1. Clone the Repository

```bash
git clone https://github.com
cd YOUR-REPO-NAME
```

### 2. (Optional) Create & Activate a Virtual Environment

**Windows (PowerShell):**

```powershell
python -m venv venv
.\venv\Scripts\Activate
```

**macOS / Linux:**

```bash
python3 -m venv venv
source venv/bin/activate
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

### 4. Launch the Streamlit App

```bash
python -m streamlit run app.py
```

Once started, open **`http://localhost:8501`** in your web browser.

---

## 🛠️ Tech Stack

- **Data Processing & ML:** `pandas`, `numpy`, `scikit-learn`, `xgboost`, `joblib`, `pyarrow`
- **Visualization:** `matplotlib`, `seaborn`
- **Deployment & UI:** `streamlit`, Streamlit Community Cloud
