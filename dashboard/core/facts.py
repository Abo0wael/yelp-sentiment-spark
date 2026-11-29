"""Project facts that the notebooks printed but did not export as tables.

Everything here comes from README.md, PROPOSAL.md or the printed notebook
outputs. Nothing is estimated. The notebook each value comes from is noted
next to it so the numbers can be traced back.
"""

SPARK_VERSION = "4.0.5"

# 01_data_preparation.ipynb / README "Phase 1 Results"
DATASET = {
    "name": "Yelp Open Dataset",
    "url": "https://www.kaggle.com/datasets/yelp-dataset/yelp-dataset",
    "license": "Yelp Dataset User Agreement: academic, non-commercial use only",
    "raw_reviews": 6_990_280,
    "removed_neutral": 691_934,      # 3-star reviews
    "removed_short_or_dup": 167,
    "removed_total": 692_101,
    "clean_reviews": 6_298_179,
    "businesses": 150_346,
    "positive": 4_684_444,
    "negative": 1_613_735,
    "first_date": "2005-02-16",
    "last_date": "2022-01-19",
    "review_json_gb": 5.0,
    "categories": 1_312,
}

# 02_spark_processing.ipynb: reviews per star rating (also 02_eda_preprocessing.ipynb, Task 1)
STARS = [  # (stars, label, reviews, average words)
    (5, 1, 3_231_568, 84.5),
    (4, 1, 1_452_876, 108.0),
    (2, 0, 544_228, 134.3),
    (1, 0, 1_069_507, 134.0),
]

# 02_spark_processing.ipynb: findings that filter on the review text
TEXT_FINDINGS = {
    "long_reviews": 56_681,          # reviews with more than 500 words
    "long_reviews_share": 0.0090,
    "long_positive_share": 0.416,
    "refund_reviews": 49_284,        # reviews that mention "refund"
    "refund_positive_share": 0.088,
}

# 02_spark_processing.ipynb: data quality checks
QUALITY = [
    ("Null values in reviews", "0 in all 7 columns"),
    ("Businesses without categories", "103, filled with “Unknown”"),
    ("Duplicate review / business IDs", "0 / 0"),
    ("Stars outside 1, 2, 4, 5 · label mismatches", "0 / 0"),
    ("Reviews without a matching business", "0 (left_anti join)"),
    ("Spark SQL vs DataFrame API", "4 of 4 queries match exactly"),
]

# 02_spark_processing.ipynb, Section 6: the text preprocessing pipeline
PREPROCESSING = {
    "sample_reviews": 314_338,
    "tokens_before": 97.3,
    "tokens_after": 54.6,
    "share_removed": 0.439,
    "vocab_before": 118_778,
    "vocab_after": 118_665,
    "kept_words": ["again", "against", "but", "few", "more", "most", "no", "nor", "not",
                   "off", "only", "over", "too", "very"],
}

# 02_spark_processing.ipynb: one of the handmade test sentences, shown stage by stage
PIPELINE_EXAMPLE = {
    "input": "This is NOT good. I didn't like it at all!!",
    "clean_text": "this is not good i did not like it at all",
    "filtered": ["not", "good", "not", "like"],
    "bigrams": ["not good", "good not", "not like"],
}

# 03_modeling.ipynb: data, features and class weights
TRAINING = {
    "data_fraction": 0.2,
    "reviews_used": 1_258_849,
    "train": 1_006_523,
    "train_positive": 748_837,
    "train_negative": 257_686,
    "test": 252_326,
    "test_negative": 64_473,
    "test_positive": 187_853,
    "vocab_words": 20_000,
    "vocab_pairs": 20_000,
    "features": 40_000,
    "min_df": 5,
    "top_words_coverage": 0.982,
    "weight_negative": 1.953,
    "weight_positive": 0.672,
}

FINAL_MODEL = {
    "name": "Logistic Regression",
    "reg_param": 0.01,
    "elastic_net": 0.0,
}

# 03_modeling.ipynb, Section 5: 3-fold cross-validation on a 10% training sample
CROSS_VALIDATION = {
    "minutes": 24.4,
    "folds": 3,
    "sample": 0.10,
    "grid": [  # (regParam, elasticNetParam, average F1)
        (0.001, 0.0, 0.9527), (0.001, 0.5, 0.9576),
        (0.01, 0.0, 0.9578), (0.01, 0.5, 0.9390),
        (0.1, 0.0, 0.9612), (0.1, 0.5, 0.8468),
    ],
    "best": (0.1, 0.0),
}

# 03_modeling.ipynb, Section 7.3: `predict_sentiment()` demo output
DEMO_PREDICTIONS = [  # (text, P(positive), what it shows)
    ("The food was cold and the waiter was rude. Never coming back.", 0.02, "Clear negative"),
    ("Absolutely loved it! Best tacos in town and super friendly staff.", 0.98, "Clear positive"),
    ("The pizza was not good at all.", 0.24, "Negation"),
    ("Not bad, actually. I would come back.", 0.53, "Double negation"),
    ("Oh great, another hour of waiting for cold food. Just what I needed!", 0.15, "Sarcasm"),
]

# 03_modeling.ipynb, Section 7.2: the most confident mistakes (texts as printed, truncated)
ERROR_CASES = [
    {
        "title": "Label noise",
        "body": "The text and the star rating disagree. The model reads the text correctly, "
                "but the label comes from the stars. 6 of the 10 most confident mistakes are like this.",
        "quote": "A solid 2 stars! Stumbled upon this place while driving around. Food was absolutely "
                 "awesome, service very very good, decor was ok…",
        "meta": "1–2 stars · P(positive) = 1.00",
    },
    {
        "title": "Mixed opinions",
        "body": "Praise and a deal-breaker in the same review. A bag of words cannot tell which part "
                "matters more, and updated reviews mix two visits in one text.",
        "quote": "Great food, but I'll never be back. Had a mouse run across my foot while exiting "
                 "the bathroom downstairs…",
        "meta": "4–5 stars · P(positive) = 0.003",
    },
    {
        "title": "Sarcasm",
        "body": "A known weakness of bag-of-words models. This one was still classified correctly "
                "because “waiting” and “cold food” outweigh “great”.",
        "quote": "Oh great, another hour of waiting for cold food. Just what I needed!",
        "meta": "Demo sentence · P(positive) = 0.15",
    },
]

# PROPOSAL.md / README: the project phases
PHASES = [
    {
        "n": "01", "title": "Proposal & dataset", "notebook": "01_data_preparation.ipynb",
        "body": "Download the Yelp Open Dataset with the Kaggle API, drop 3-star reviews, label "
                "4–5 stars Positive and 1–2 stars Negative, and store the result as Parquet on Drive.",
        "out": "reviews_clean.parquet · business.parquet",
        "status": "done",
    },
    {
        "n": "02", "title": "Cleaning & Spark processing", "notebook": "02_spark_processing.ipynb",
        "body": "Data-quality checks, aggregations, joins, Spark SQL and window functions on all "
                "6.3M reviews, plus the reusable text-preprocessing pipeline.",
        "out": "models/preprocessing_pipeline · dashboard_data/",
        "status": "done",
    },
    {
        "n": "03", "title": "EDA & machine learning", "notebook": "02_eda_preprocessing.ipynb · 03_modeling.ipynb",
        "body": "Explore distributions and trends, build TF-IDF features, train Logistic Regression and "
                "Naive Bayes with class weights, tune with cross-validation and evaluate on a held-out test set.",
        "out": "models/sentiment_model · dashboard_data/model_*",
        "status": "done",
    },
    {
        "n": "04", "title": "Interactive dashboard", "notebook": "04_dashboard_data.ipynb · dashboard/ · 05_llm_comparison.ipynb",
        "body": "This application: sentiment by year, city and category, model results, and live "
                "classification of new reviews.",
        "out": "Streamlit app",
        "status": "current",
    },
    {
        "n": "05", "title": "Report & presentation", "notebook": "",
        "body": "Document the methods, results and insights.",
        "out": "Final report · slides",
        "status": "planned",
    },
]

# README "Spark features used"
SPARK_FEATURES = [
    ("DataFrames & Parquet", "Schemas, reading and writing Parquet on Drive"),
    ("Missing values", "One-pass null counts, empty-string checks, when() fills"),
    ("Transformations", "withColumn, select, filter, between, when"),
    ("Aggregations", "groupBy / agg, countDistinct, percentile_approx"),
    ("Joins", "left_anti key check, broadcast inner join, left_semi"),
    ("Arrays", "split + explode for business categories"),
    ("Spark SQL", "Temp views, JOIN, HAVING, LATERAL VIEW, CTEs"),
    ("Window functions", "RANK() OVER (PARTITION BY state …)"),
    ("Spark ML Pipeline", "SQLTransformer, RegexTokenizer, StopWordsRemover, NGram"),
    ("MLlib", "CountVectorizer, IDF, LogisticRegression, NaiveBayes, CrossValidator"),
    ("Caching & sampling", "cache() / unpersist(), sample(0.05, seed=42)"),
]

# 03_modeling.ipynb, "Discussion preparation" Q15
LIMITATIONS = [
    ("Context", "Bag-of-words models miss sarcasm, mixed opinions and negation spread over several words."),
    ("Label noise", "Labels come from stars, not from the text, which caps the accuracy any text model can reach."),
    ("Temporal drift", "The positive share fell from 87.7% (2005) to 70.6% (2021); a time-based split would test this."),
    ("Scale", "Trained on 20% of the data on one Colab machine; the same code runs unchanged on a cluster."),
]
