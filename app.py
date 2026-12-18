import streamlit as st
import pandas as pd
import numpy as np
import re
import os
from scipy.sparse import csr_matrix
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# --- PAGE CONFIGURATION ---
st.set_page_config(
    page_title="PageTurner | Hybrid Book Recommendation System",
    page_icon="📚",
    layout="wide",
    initial_sidebar_state="expanded"
)

# --- CACHED DATA LOADING & MODEL TRAINING PIPELINE ---
@st.cache_resource
def load_and_train_models():
    # Automatically scan for Dataset folders in Drive or local workspace
    base_path = '.'
    for root, dirs, files in os.walk('/content'):
        if 'Books.csv' in files:
            base_path = root
            break
        for d in dirs:
            if 'book_recommendation' in d.lower() or 'dataset' in d.lower():
                candidate = os.path.join(root, d)
                if os.path.exists(os.path.join(candidate, 'Books.csv')):
                    base_path = candidate
                    break

    books_path = os.path.join(base_path, 'Books.csv')
    ratings_path = os.path.join(base_path, 'Ratings.csv')

    if not os.path.exists(books_path) or not os.path.exists(ratings_path):
        return None, None, None, None, None, None, np.array([]), None, None, {}, {}

    books_df = pd.read_csv(books_path, sep=',', encoding='latin-1', on_bad_lines='skip', low_memory=False)
    ratings_df = pd.read_csv(ratings_path, sep=',', encoding='latin-1', on_bad_lines='skip', low_memory=False)

    books_clean = books_df.drop_duplicates().copy()
    books_clean['Book-Author'] = books_clean['Book-Author'].fillna('Unknown')
    books_clean['Publisher'] = books_clean['Publisher'].fillna('Unknown')

    ratings_clean = ratings_df.drop_duplicates().copy()
    valid_isbns = set(books_clean['ISBN'])
    ratings_clean = ratings_clean[ratings_clean['ISBN'].isin(valid_isbns)]
    explicit_clean = ratings_clean[ratings_clean['Book-Rating'] > 0].copy()

    if explicit_clean.empty:
        return None, None, None, pd.DataFrame(), {}, {}, np.array([]), None, None, {}, {}

    book_stats = explicit_clean.groupby('ISBN').agg(
        num_ratings=('Book-Rating', 'count'),
        avg_rating=('Book-Rating', 'mean')
    ).reset_index()

    C = explicit_clean['Book-Rating'].mean()
    m = 50
    qualified_books = book_stats[book_stats['num_ratings'] >= m].copy()

    def bayesian_weighted_rating(df):
        v = df['num_ratings']
        R = df['avg_rating']
        return (v / (v + m) * R) + (m / (v + m) * C)

    if not qualified_books.empty:
        qualified_books['weighted_rating'] = bayesian_weighted_rating(qualified_books)
        qualified_books = qualified_books.sort_values(by='weighted_rating', ascending=False)

    popularity_recommendations = qualified_books.merge(
        books_clean[['ISBN', 'Book-Title', 'Book-Author', 'Year-Of-Publication', 'Image-URL-L']],
        on='ISBN', how='inner'
    ).drop_duplicates(subset=['Book-Title'])

    user_counts = explicit_clean['User-ID'].value_counts()
    active_users = user_counts[user_counts >= 5].index
    book_counts = explicit_clean['ISBN'].value_counts()
    popular_books = book_counts[book_counts >= 5].index

    cf_df = explicit_clean[explicit_clean['User-ID'].isin(active_users) & explicit_clean['ISBN'].isin(popular_books)].copy()
    cf_metadata = cf_df.merge(books_clean[['ISBN', 'Book-Title']], on='ISBN', how='inner')
    cf_grouped = cf_metadata.groupby(['User-ID', 'Book-Title'])['Book-Rating'].mean().reset_index()

    if cf_grouped.empty:
        sparse_book_user = csr_matrix((0, 0))
        index_to_title, title_to_index = {}, {}
        book_similarity_matrix = np.array([[]])
    else:
        cf_grouped['User-ID'] = cf_grouped['User-ID'].astype('category')
        cf_grouped['Book-Title'] = cf_grouped['Book-Title'].astype('category')
        user_codes = cf_grouped['User-ID'].cat.codes
        book_codes = cf_grouped['Book-Title'].cat.codes
        ratings_vals = cf_grouped['Book-Rating'].values

        sparse_book_user = csr_matrix((ratings_vals, (book_codes, user_codes)))
        index_to_title = dict(enumerate(cf_grouped['Book-Title'].cat.categories))
        title_to_index = {title: index for index, title in index_to_title.items()}
        book_similarity_matrix = cosine_similarity(sparse_book_user) if sparse_book_user.shape[0] > 0 else np.array([[]])

    content_books = books_clean.drop_duplicates(subset=['Book-Title']).reset_index(drop=True)
    content_books['combined_metadata'] = content_books['Book-Title'].fillna('') + ' ' + content_books['Book-Author'].fillna('') + ' ' + content_books['Publisher'].fillna('')

    tfidf = TfidfVectorizer(stop_words='english', min_df=1, max_features=25000)
    tfidf_matrix = tfidf.fit_transform(content_books['combined_metadata']) if not content_books.empty else None

    title_to_idx_content = {title.lower(): idx for idx, title in enumerate(content_books['Book-Title'])}
    idx_to_title_content = {idx: title for idx, title in enumerate(content_books['Book-Title'])}

    return (
        books_clean, explicit_clean, book_stats, popularity_recommendations,
        index_to_title, title_to_index, book_similarity_matrix,
        content_books, tfidf_matrix, title_to_idx_content, idx_to_title_content
    )

(
    books_clean, explicit_clean, book_stats, popularity_recommendations,
    index_to_title, title_to_index, book_similarity_matrix,
    content_books, tfidf_matrix, title_to_idx_content, idx_to_title_content
) = load_and_train_models()

if books_clean is None or books_clean.empty:
    st.error("❌ **Dataset Error:** Could not locate `Books.csv` or `Ratings.csv`. Please ensure your dataset files are inside your Google Drive folder.")
    st.stop()

def min_max_normalize(series):
    if series.empty:
        return series
    min_val, max_val = series.min(), series.max()
    if max_val - min_val == 0:
        return pd.Series(1.0, index=series.index)
    return (series - min_val) / (max_val - min_val)

def recommend_similar_books(book_title, top_n=50):
    if not title_to_index or book_similarity_matrix.size == 0:
        return pd.DataFrame()
    matched_titles = [title for title in title_to_index if book_title.lower() in title.lower()]
    if not matched_titles:
        return pd.DataFrame()
    resolved_title = matched_titles[0]
    book_idx = title_to_index[resolved_title]
    similarity_scores = book_similarity_matrix[book_idx]
    similar_indices = np.argsort(similarity_scores)[::-1]
    similar_indices = [idx for idx in similar_indices if idx != book_idx]

    recommendations = []
    for idx in similar_indices:
        rec_title = index_to_title[idx]
        score = similarity_scores[idx]
        if score <= 0:
            continue
        meta = books_clean[books_clean['Book-Title'] == rec_title].head(1)
        if meta.empty:
            continue
        stats = book_stats[book_stats['ISBN'].isin(books_clean[books_clean['Book-Title'] == rec_title]['ISBN'])]
        avg_rating = stats['avg_rating'].mean() if not stats.empty else np.nan
        recommendations.append({
            'Book-Title': rec_title,
            'Book-Author': meta['Book-Author'].values[0],
            'Similarity-Score': round(float(score), 4),
            'Average-Rating': round(avg_rating, 2) if not pd.isna(avg_rating) else "No Ratings",
            'ISBN': meta['ISBN'].values[0],
            'Image-URL-L': meta['Image-URL-L'].values[0]
        })
        if len(recommendations) >= top_n:
            break
    return pd.DataFrame(recommendations)

def recommend_content_books(book_title, top_n=50):
    if not title_to_idx_content or tfidf_matrix is None:
        return pd.DataFrame()
    query = book_title.lower()
    matched_titles = [title for title in title_to_idx_content if query in title]
    if not matched_titles:
        return pd.DataFrame()
    resolved_key = matched_titles[0]
    idx = title_to_idx_content[resolved_key]

    query_vector = tfidf_matrix[idx]
    similarity_scores = cosine_similarity(query_vector, tfidf_matrix).flatten()
    similar_indices = np.argsort(similarity_scores)[::-1]
    similar_indices = [i for i in similar_indices if i != idx]

    recommendations = []
    for sim_idx in similar_indices:
        score = similarity_scores[sim_idx]
        if score <= 0:
            continue
        row = content_books.iloc[sim_idx]
        recommendations.append({
            'Book-Title': row['Book-Title'],
            'Book-Author': row['Book-Author'],
            'Similarity-Score': round(float(score), 4),
            'ISBN': row['ISBN'],
            'Image-URL-L': row['Image-URL-L']
        })
        if len(recommendations) >= top_n:
            break
    return pd.DataFrame(recommendations)

def extract_base_title(title):
    if not isinstance(title, str):
        return ""
    cleaned = re.sub(r'\s*\(.*?\)', '', title)
    cleaned = re.split(r'[:\u2013\u2014\-]', cleaned)[0]
    return cleaned.strip().lower()

def get_hybrid_recommendations(book_title, top_n=10, w_cf=0.4, w_cb=0.4, w_pop=0.2):
    cb_candidates = recommend_content_books(book_title, top_n=50)
    cf_candidates = recommend_similar_books(book_title, top_n=50)

    resolved_input_title = book_title
    if not cb_candidates.empty:
        matched = [t for t in title_to_idx_content if book_title.lower() in t]
        if matched:
            resolved_input_title = idx_to_title_content[title_to_idx_content[matched[0]]]
    elif not cf_candidates.empty:
        matched = [t for t in title_to_index if book_title.lower() in t.lower()]
        if matched:
            resolved_input_title = index_to_title[title_to_index[matched[0]]]

    pool = {}
    if not cb_candidates.empty:
        cb_candidates['norm_score'] = min_max_normalize(cb_candidates['Similarity-Score'])
        for _, row in cb_candidates.iterrows():
            title = row['Book-Title']
            pool[title] = {
                'Book-Title': title,
                'Book-Author': row['Book-Author'],
                'ISBN': row['ISBN'],
                'Image-URL-L': row['Image-URL-L'],
                'cb_score': row['norm_score'],
                'cf_score': 0.0,
                'pop_score': 0.0,
                'Sources': ['Content-Based']
            }

    if not cf_candidates.empty:
        cf_candidates['norm_score'] = min_max_normalize(cf_candidates['Similarity-Score'])
        for _, row in cf_candidates.iterrows():
            title = row['Book-Title']
            if title in pool:
                pool[title]['cf_score'] = row['norm_score']
                pool[title]['Sources'].append('Collaborative')
            else:
                meta = books_clean[books_clean['Book-Title'] == title].head(1)
                isbn = meta['ISBN'].values[0] if not meta.empty else row.get('ISBN', 'Unknown')
                img = meta['Image-URL-L'].values[0] if not meta.empty else row.get('Image-URL-L', '')
                author = meta['Book-Author'].values[0] if not meta.empty else row['Book-Author']
                pool[title] = {
                    'Book-Title': title,
                    'Book-Author': author,
                    'ISBN': isbn,
                    'Image-URL-L': img,
                    'cb_score': 0.0,
                    'cf_score': row['norm_score'],
                    'pop_score': 0.0,
                    'Sources': ['Collaborative']
                }

    if not pool:
        return pd.DataFrame(), resolved_input_title

    pool_titles = list(pool.keys())
    matched_pop = popularity_recommendations[popularity_recommendations['Book-Title'].isin(pool_titles)].copy()
    if not matched_pop.empty:
        matched_pop['norm_score'] = min_max_normalize(matched_pop['weighted_rating'])
        for _, row in matched_pop.iterrows():
            title = row['Book-Title']
            if title in pool:
                pool[title]['pop_score'] = row['norm_score']
                pool[title]['Sources'].append('Popularity')

    hybrid_df = pd.DataFrame(list(pool.values()))
    hybrid_df['Ensemble-Score'] = (
        w_cf * hybrid_df['cf_score'] +
        w_cb * hybrid_df['cb_score'] +
        w_pop * hybrid_df['pop_score']
    )

    base_query_title = extract_base_title(resolved_input_title)
    hybrid_df['Base-Title'] = hybrid_df['Book-Title'].apply(extract_base_title)
    hybrid_df = hybrid_df[hybrid_df['Base-Title'] != base_query_title]
    hybrid_df = hybrid_df.drop_duplicates(subset=['Base-Title'])
    hybrid_df = hybrid_df.sort_values(by='Ensemble-Score', ascending=False)

    results = []
    for _, row in hybrid_df.head(top_n).iterrows():
        title = row['Book-Title']
        stats = book_stats[book_stats['ISBN'].isin(books_clean[books_clean['Book-Title'] == title]['ISBN'])]
        avg_rating = stats['avg_rating'].mean() if not stats.empty else np.nan

        results.append({
            'Book-Title': title,
            'Book-Author': row['Book-Author'],
            'ISBN': row['ISBN'],
            'Average-Rating': round(avg_rating, 2) if not pd.isna(avg_rating) else "No Ratings",
            'Ensemble-Score': round(float(row['Ensemble-Score']), 4),
            'Image-URL-L': row['Image-URL-L']
        })

    return pd.DataFrame(results), resolved_input_title

st.sidebar.markdown("### 📖 Navigation")
app_mode = st.sidebar.radio("Choose a section:", ["Recommendation Engine", "About & Model Metrics"])

if app_mode == "Recommendation Engine":
    st.title("📚 PageTurner: Hybrid Book Recommendation System")
    st.markdown("Discover your next favorite read powered by Collaborative Filtering, Content-Based TF-IDF, and Bayesian Popularity blending.")

    user_query = st.text_input("Enter a Book Title:", placeholder="e.g., The Fellowship of the Ring")

    if user_query:
        with st.spinner("Searching library database..."):
            recs_df, matched_title = get_hybrid_recommendations(user_query, top_n=10)
            st.success(f"✓ Matched Library Title: **'{matched_title}'**")

            if recs_df.empty:
                st.error(f"❌ No reliable recommendations found for '{user_query}'. Please try another book title.")
            else:
                st.markdown(f"### Top Recommendations for *{matched_title}*")
                for _, book in recs_df.iterrows():
                    img_url = book.get('Image-URL-L', '')
                    if not isinstance(img_url, str) or not img_url.startswith('http'):
                        img_url = "https://via.placeholder.com/150?text=No+Cover"

                    st.markdown(f"""
                    <div style="background: #ffffff; border: 1px solid #eaeaea; border-radius: 8px; padding: 14px; margin-bottom: 12px; display: flex; gap: 15px;">
                        <img src="{img_url}" width="75" height="100" style="border-radius: 4px; object-fit: cover;" onerror="this.src='https://via.placeholder.com/150?text=No+Cover';">
                        <div>
                            <h4 style="margin: 0; color: #2c3e50;">{book['Book-Title']}</h4>
                            <p style="margin: 3px 0; color: #7f8c8d;"><b>Author:</b> {book['Book-Author']}</p>
                            <p style="margin: 3px 0; color: #27ae60;"><b>Rating:</b> ⭐ {book['Average-Rating']}</p>
                            <p style="margin: 3px 0; color: #8e44ad;"><b>Score:</b> {book['Ensemble-Score']}</p>
                            <p style="margin: 3px 0; color: #95a5a6; font-size: 11px;"><b>ISBN:</b> {book['ISBN']}</p>
                        </div>
                    </div>
                    """, unsafe_allow_html=True)

elif app_mode == "About & Model Metrics":
    st.title("ℹ️ About & Evaluation Metrics")
    st.markdown("This app runs the **Original Hybrid (Blended)** recommendation system combining Collaborative Filtering, Content-Based TF-IDF, and Popularity metadata scores.")
    col1, col2, col3 = st.columns(3)
    col1.metric("Precision@10", "0.0045")
    col2.metric("Recall@10", "0.0127")
    col3.metric("NDCG@10", "0.0065")
