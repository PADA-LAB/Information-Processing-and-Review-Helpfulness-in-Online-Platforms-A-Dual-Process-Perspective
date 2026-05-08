import re
import numpy as np
import pandas as pd


# =============================
# 0) Depth (stopword 제거 후 단어 수)
# =============================
import nltk
from nltk.corpus import stopwords

try:
    STOP_WORDS = set(stopwords.words("english"))
except LookupError:
    nltk.download("stopwords")
    STOP_WORDS = set(stopwords.words("english"))

def _tokenize_en(text: str) -> list[str]:
    return re.findall(r"\b[a-z]+\b", (text or "").lower())

def compute_depth(text: str) -> int:
    tokens = _tokenize_en(text)
    return sum(1 for w in tokens if w not in STOP_WORDS)


# =============================
# 1) Breadth (NMF + KL, q=전체 리뷰 평균)
#   Breadth_j = Σ p_ij * log10(p_ij / q_i)
# =============================
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.decomposition import NMF

def _row_normalize(mat: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    denom = np.clip(mat.sum(axis=1, keepdims=True), eps, None)
    return mat / denom

def _kl_divergence_log10(p: np.ndarray, q: np.ndarray, eps: float = 1e-10) -> float:
    p = np.clip(p, eps, 1.0)
    q = np.clip(q, eps, 1.0)
    return float(np.sum(p * np.log10(p / q)))

def compute_breadth_nmf_global_q(
    df: pd.DataFrame,
    text_col: str = "review_text",
    n_topics: int = 10,
    max_features: int = 5000,
    random_state: int = 42,
) -> pd.Series:
    texts = df[text_col].fillna("").astype(str).values

    vectorizer = TfidfVectorizer(stop_words="english", max_features=max_features)
    X = vectorizer.fit_transform(texts)

    nmf_model = NMF(n_components=n_topics, random_state=random_state)
    W = nmf_model.fit_transform(X)  # (n_reviews, K)

    P = _row_normalize(W)           # p^(j)
    q = P.mean(axis=0)              # q = average topic distribution across all reviews

    breadth_vals = [_kl_divergence_log10(P[i], q) for i in range(P.shape[0])]
    return pd.Series(breadth_vals, index=df.index, name="Breadth")


# =============================
# 2) Readability (FRE)
# =============================
import textstat

def compute_fre(text: str) -> float:
    return float(textstat.flesch_reading_ease(text or ""))


# =============================
# 3) Rating Deviation (Average_Rating 컬럼 사용)
#   RatingDeviation_j = |rating_j - Average_Rating|
# =============================
def compute_rating_deviation(df: pd.DataFrame, rating_col: str = "rating", avg_col: str = "Average_Rating") -> pd.Series:
    return (df[rating_col] - df[avg_col]).abs().rename("RatingDeviation")


# =============================
# 4) Length features (문자 수)
# =============================
def compute_length_features(
    df: pd.DataFrame,
    text_col: str = "review_text",
    title_col: str = "review_title",
) -> pd.DataFrame:
    out = pd.DataFrame(index=df.index)
    out["ReviewLength"] = df[text_col].fillna("").astype(str).str.len()
    out["TitleLength"] = df[title_col].fillna("").astype(str).str.len() if title_col in df.columns else np.nan
    return out


# =============================
# 5) time_lapsed
#   - Crawled_date를 고정 문자열로 채움
#   - Posted_Date: format='%m-%d-%y'
#   - Crawled_date: format='%y-%m-%d'
#   - time_lapsed = (Crawled_date - Posted_Date).dt.days
# =============================
def compute_time_lapsed(
    df: pd.DataFrame,
    posted_col: str = "Posted_Date",
    crawled_date_str: str = "24-12-05",
) -> pd.Series:
    posted = pd.to_datetime(df[posted_col], format="%m-%d-%y", errors="coerce")
    crawled = pd.to_datetime(pd.Series([crawled_date_str] * len(df), index=df.index), format="%y-%m-%d", errors="coerce")
    return (crawled - posted).dt.days.rename("time_lapsed")


# =============================
# 6) Feature 생성
# =============================
def build_features(
    df: pd.DataFrame,
    text_col: str = "review_text",
    title_col: str = "review_title",
    rating_col: str = "rating",
    avg_rating_col: str = "Average_Rating",
    posted_col: str = "Posted_Date",
    crawled_date_str: str = "24-12-05",
    n_topics: int = 10,
    max_features: int = 5000,
    random_state: int = 42,
) -> pd.DataFrame:
    feats = pd.DataFrame(index=df.index)

    feats["Depth"] = df[text_col].fillna("").astype(str).apply(compute_depth)
    feats["Breadth"] = compute_breadth_nmf_global_q(
        df, text_col=text_col, n_topics=n_topics, max_features=max_features, random_state=random_state
    )
    feats["FRE"] = df[text_col].fillna("").astype(str).apply(compute_fre)


    feats["RatingDeviation"] = compute_rating_deviation(df, rating_col=rating_col, avg_col=avg_rating_col)
    feats = pd.concat([feats, compute_length_features(df, text_col=text_col, title_col=title_col)], axis=1)

    if posted_col in df.columns:
        feats["time_lapsed"] = compute_time_lapsed(
            df, posted_col=posted_col, crawled_date_str=crawled_date_str
        )

    return feats


# =============================
# 사용 예시
# =============================
# features_df = build_features(
#     df,
#     crawled_date_str="24-12-05",
#     n_topics=10,
# )
# df = pd.concat([df, features_df], axis=1)