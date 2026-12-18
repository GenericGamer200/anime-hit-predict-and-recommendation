import streamlit as st
import pandas as pd
import numpy as np
import joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

st.set_page_config(page_title="Anime Hit Predictor & Recommender", page_icon="🎌", layout="wide")

@st.cache_resource
def load_assets():
    model = joblib.load("anime_hit_classifier.joblib")
    df = pd.read_parquet("anime_catalog.parquet")
    
    # 1. Remove Hentai / Rx-rated entries for clean SFW recommendations
    df = df[~df['rating'].fillna('').str.contains('Rx|Hentai', case=False, na=False)].copy()
    df = df[~df['genres'].fillna('').str.contains('Hentai|Erotica', case=False, na=False)].copy()
    df = df.reset_index(drop=True)
    
    # 2. Score the catalog using your trained Random Forest pipeline
    df['primary_studio'] = df['studios'].fillna('Unknown').apply(lambda x: x.split(',')[0].strip())
    df['text_features'] = (
        df['genres'].fillna('') + ' ' +
        df['themes'].fillna('') + ' ' +
        df['demographics'].fillna('') + ' ' +
        df['synopsis'].fillna('')
    )
    model_cols = ['type', 'source', 'rating', 'primary_studio', 'episodes', 'duration_min', 'text_features']
    df['ai_hit_prob'] = model.predict_proba(df[model_cols])[:, 1]
    
    # 3. Give Genres, Themes, and Demographics 3x weight over raw synopsis words
    genres_clean = df['genres'].fillna('').str.replace(',', ' ')
    themes_clean = df['themes'].fillna('').str.replace(',', ' ')
    demo_clean = df['demographics'].fillna('').str.replace(',', ' ')
    
    df['combined_text'] = (
        (genres_clean + ' ') * 3 +
        (themes_clean + ' ') * 3 +
        (demo_clean + ' ') * 2 +
        df['synopsis'].fillna('')
    )
    
    tfidf = TfidfVectorizer(max_features=5000, stop_words='english', ngram_range=(1, 2))
    tfidf_matrix = tfidf.fit_transform(df['combined_text'])
    return model, df, tfidf, tfidf_matrix

model, df, tfidf, tfidf_matrix = load_assets()

st.title("🎌 Anime Hit Predictor & Recommendation System")
st.markdown("End-to-End Machine Learning Project: Predict if an anime concept will become a **Top-Tier Hit (MAL Score ≥ 7.5)** using our tuned **Random Forest** pipeline, and discover similar titles.")

tab1, tab2 = st.tabs(["🔮 Hit Score Predictor (ML Model)", "🎬 Anime Recommender"])

# ==========================================
# TAB 1: SUPERVISED HIT PREDICTION
# ==========================================
with tab1:
    st.subheader("Test Your Anime Concept")
    col1, col2 = st.columns(2)
    
    with col1:
        anime_type = st.selectbox("Format Type", ["TV", "Movie", "OVA", "ONA", "Special"])
        source = st.selectbox("Source Material", ["Manga", "Light novel", "Original", "Visual novel", "Web manga", "Game", "Novel"])
        rating = st.selectbox("Age Rating", [
            "PG-13 - Teens 13 or older",
            "R - 17+ (violence & profanity)",
            "PG - Children",
            "G - All Ages",
            "R+ - Mild Nudity"
        ])
        studio = st.text_input("Primary Animation Studio", value="Madhouse")
        
    with col2:
        episodes = st.number_input("Number of Episodes", min_value=1, max_value=1000, value=12)
        duration_min = st.number_input("Duration per Episode (minutes)", min_value=1, max_value=180, value=24)
        genres = st.text_input("Genres & Themes (comma-separated)", value="Action, Adventure, Fantasy")
        synopsis = st.text_area("Plot Synopsis", value="An elven mage travels across the continent after defeating the Demon King to understand human emotions and magic.", height=105)

    if st.button("Predict Hit Potential 🚀", type="primary"):
        input_df = pd.DataFrame([{
            'type': anime_type,
            'source': source,
            'rating': rating,
            'primary_studio': studio.strip() if studio.strip() else "Unknown",
            'episodes': episodes,
            'duration_min': duration_min,
            'text_features': f"{genres} {synopsis}"
        }])
        
        pred = model.predict(input_df)[0]
        prob = model.predict_proba(input_df)[0][1]
        
        st.divider()
        if pred == 1:
            st.success("### 🌟 Predicted: TOP-TIER HIT ANIME (Score ≥ 7.5)")
        else:
            st.info("### 📺 Predicted: STANDARD / AVERAGE ANIME (Score < 7.5)")
            
        st.metric("Hit Probability Score", f"{prob:.1%}")
        st.progress(float(prob))

# ==========================================
# TAB 2: HYBRID CONTENT + RF RECOMMENDER
# ==========================================
with tab2:
    st.subheader("Find Similar Anime")
    col_a, col_b, col_c = st.columns([2, 1, 1])
    with col_a:
        search_mode = st.radio("Search by:", ["Pick an Existing Anime", "Describe a Plot / Vibe"], horizontal=True)
    with col_b:
        min_score = st.slider("Minimum MAL Score", min_value=5.0, max_value=8.5, value=7.0, step=0.1)
    with col_c:
        exclude_same_franchise = st.checkbox("Hide direct sequels/same title", value=False)
    
    if search_mode == "Pick an Existing Anime":
        selected_title = st.selectbox("Choose an anime:", df['name'].tolist())
        idx = df[df['name'] == selected_title].index[0]
        sim_scores = cosine_similarity(tfidf_matrix[idx], tfidf_matrix).flatten()
        
        target_genres = set(str(df.loc[idx, 'genres']).split(', '))
        genre_bonus = df['genres'].fillna('').apply(
            lambda g: 0.15 if len(target_genres.intersection(set(g.split(', ')))) > 0 else 0.0
        ).values
        final_scores = sim_scores + genre_bonus + (df['ai_hit_prob'].values * 0.05)
        
        sorted_indices = final_scores.argsort()[::-1]
        top_indices = []
        base_word = selected_title.split()[0].lower()
        for i in sorted_indices:
            if i == idx:
                continue
            if df.loc[i, 'score'] < min_score:
                continue
            if exclude_same_franchise and base_word in df.loc[i, 'name'].lower():
                continue
            top_indices.append(i)
            if len(top_indices) == 5:
                break
    else:
        custom_query = st.text_input("Enter keywords or plot idea:", value="time travel psychological thriller science experiment")
        if custom_query.strip():
            q_vec = tfidf.transform([custom_query])
            sim_scores = cosine_similarity(q_vec, tfidf_matrix).flatten()
            
            # Blend text relevance with your trained Random Forest Hit Probability
            quality_boost = np.where(sim_scores > 0.05, df['ai_hit_prob'].values * 0.15, 0.0)
            final_scores = sim_scores + quality_boost
            
            sorted_indices = final_scores.argsort()[::-1]
            top_indices = [i for i in sorted_indices if df.loc[i, 'score'] >= min_score][:5]
        else:
            top_indices = []

    if len(top_indices) > 0:
        cols = st.columns(5)
        for col, i in zip(cols, top_indices):
            row = df.iloc[i]
            with col:
                if pd.notna(row['image_url']):
                    st.image(row['image_url'], use_container_width=True)
                st.markdown(f"**{row['name']}**")
                st.caption(f"⭐ MAL: {row['score']} | 🔥 AI Hit: {row['ai_hit_prob']:.0%}")
                st.caption(f"🏷️ {row['genres']} | {row['themes']}")
    else:
        st.warning("No matches found above that minimum score—try lowering the Minimum MAL Score slider.")
