"""Results recorded in the notebook outputs (Spark 4.0.5 run on Colab).

These are NOT sample or mock values. Every number below was copied from the
printed output of the notebooks in this repository, so the dashboard can still
present the project when the Parquet exports in `dashboard_data/` are not
available on this machine. The live Parquet tables always take precedence
(see `core/data.py`), and every section of the UI says which source it shows.

Where a notebook printed only part of an exported table (for example the top
15 of 50 cities), the recorded table is marked as a subset in `RECORDED_META`.
"""

import pandas as pd

# 02_spark_processing.ipynb: `yearly_df.show(20)`  (all 18 rows)
YEARLY_STATS = pd.DataFrame(
    [
        (2005, 683, 0.8770, 4.126, 71.6),
        (2006, 3_201, 0.8903, 4.198, 98.4),
        (2007, 12_458, 0.8511, 4.066, 120.1),
        (2008, 39_220, 0.8384, 3.982, 138.8),
        (2009, 61_614, 0.7952, 3.869, 137.3),
        (2010, 115_549, 0.7938, 3.865, 134.0),
        (2011, 194_809, 0.7802, 3.835, 129.2),
        (2012, 245_187, 0.7621, 3.793, 125.5),
        (2013, 332_536, 0.7552, 3.789, 119.8),
        (2014, 461_656, 0.7535, 3.818, 110.9),
        (2015, 616_159, 0.7486, 3.829, 103.5),
        (2016, 686_637, 0.7466, 3.846, 100.4),
        (2017, 744_886, 0.7461, 3.857, 98.0),
        (2018, 829_238, 0.7414, 3.854, 96.4),
        (2019, 832_821, 0.7335, 3.835, 94.7),
        (2020, 517_544, 0.7287, 3.839, 93.2),
        (2021, 574_499, 0.7059, 3.758, 91.9),
        (2022, 29_482, 0.7094, 3.757, 92.5),
    ],
    columns=["year", "n_reviews", "positive_share", "avg_stars", "avg_words"],
)

# 02_spark_processing.ipynb: `city_df.show(15)`  (top 15 of the 50 exported rows)
CITY_STATS = pd.DataFrame(
    [
        ("Philadelphia", "PA", 853_792, 0.7709, 3.890, 14_567),
        ("New Orleans", "LA", 567_808, 0.8109, 4.057, 6_208),
        ("Tampa", "FL", 411_866, 0.7423, 3.831, 9_047),
        ("Nashville", "TN", 405_129, 0.7661, 3.912, 6_968),
        ("Tucson", "AZ", 368_433, 0.7220, 3.770, 9_249),
        ("Indianapolis", "IN", 325_004, 0.7749, 3.916, 7_540),
        ("Reno", "NV", 321_657, 0.7324, 3.818, 5_932),
        ("Santa Barbara", "CA", 247_690, 0.8050, 4.092, 3_829),
        ("Saint Louis", "MO", 226_025, 0.7739, 3.914, 4_827),
        ("Boise", "ID", 96_513, 0.7440, 3.862, 2_937),
        ("Edmonton", "AB", 87_402, 0.7234, 3.659, 5_053),
        ("Clearwater", "FL", 80_095, 0.7360, 3.831, 2_221),
        ("Saint Petersburg", "FL", 72_269, 0.7706, 3.951, 1_663),
        ("Sparks", "NV", 67_370, 0.6868, 3.662, 1_623),
        ("Metairie", "LA", 57_910, 0.7007, 3.674, 1_643),
    ],
    columns=["city", "state", "n_reviews", "positive_share", "avg_stars", "n_businesses"],
)

# 02_spark_processing.ipynb: the three category listings that were printed
#   - top 15 categories by number of reviews
#   - the 10 most negative and 10 most positive categories with >= 50,000 reviews
CATEGORY_STATS = pd.DataFrame(
    [
        # largest categories
        ("Restaurants", 4_181_250, 0.7676, 3.897),
        ("Food", 1_624_471, 0.7937, 3.999),
        ("Nightlife", 1_348_878, 0.7730, 3.904),
        ("Bars", 1_274_334, 0.7732, 3.905),
        ("American (Traditional)", 881_445, 0.7342, 3.767),
        ("American (New)", 864_147, 0.7864, 3.959),
        ("Breakfast & Brunch", 769_304, 0.7937, 3.991),
        ("Sandwiches", 615_254, 0.7835, 3.957),
        ("Seafood", 548_088, 0.7839, 3.964),
        ("Event Planning & Services", 541_920, 0.7298, 3.777),
        ("Shopping", 485_036, 0.7057, 3.719),
        ("Pizza", 424_277, 0.7349, 3.782),
        ("Coffee & Tea", 399_032, 0.7932, 4.000),
        ("Italian", 390_815, 0.7583, 3.878),
        ("Burgers", 390_574, 0.6797, 3.570),
        # most negative (>= 50,000 reviews)
        ("Car Dealers", 63_641, 0.4773, 2.900),
        ("Real Estate", 53_540, 0.4904, 2.929),
        ("Fast Food", 207_340, 0.5280, 3.032),
        ("Auto Parts & Supplies", 59_265, 0.5361, 3.129),
        ("Hotels", 165_313, 0.5868, 3.236),
        ("Doctors", 56_447, 0.5916, 3.364),
        ("Home Services", 230_918, 0.6029, 3.391),
        ("Automotive", 229_956, 0.6032, 3.383),
        ("Auto Repair", 130_376, 0.6104, 3.424),
        ("Oil Change Stations", 54_611, 0.6202, 3.461),
        # most positive (>= 50,000 reviews)
        ("Tours", 57_921, 0.8849, 4.412),
        ("Vegan", 107_959, 0.8693, 4.303),
        ("Food Trucks", 55_328, 0.8687, 4.314),
        ("Middle Eastern", 61_324, 0.8646, 4.271),
        ("Vegetarian", 165_408, 0.8453, 4.185),
        ("Cafes", 261_021, 0.8408, 4.172),
        ("Tapas/Small Plates", 72_794, 0.8398, 4.167),
        ("French", 84_419, 0.8388, 4.162),
        ("Local Flavor", 123_267, 0.8384, 4.138),
        ("Juice Bars & Smoothies", 104_054, 0.8381, 4.189),
    ],
    columns=["category", "n_reviews", "positive_share", "avg_stars"],
)

# 02_spark_processing.ipynb: `length_df.show()`  (both rows)
LENGTH_STATS = pd.DataFrame(
    [
        (0, 1_613_735, 134.1, 98, 368, 716.3, 523),
        (1, 4_684_444, 91.8, 66, 251, 501.6, 360),
    ],
    columns=["label", "n_reviews", "avg_words", "median_words", "p95_words", "avg_chars", "median_chars"],
)

# 03_modeling.ipynb: `comparison.round(4)`  (all 4 rows)
MODEL_METRICS = pd.DataFrame(
    [
        ("Baseline (always positive)", 0.7445, 0.5543, 0.7445, 0.6354, 0.0000, 0.0000, 0.0000, 0.5000, 0.0),
        ("Logistic Regression", 0.9685, 0.9693, 0.9685, 0.9687, 0.9186, 0.9618, 0.9397, 0.9926, 214.9232),
        ("Logistic Regression (tuned)", 0.9674, 0.9684, 0.9674, 0.9677, 0.9139, 0.9631, 0.9379, 0.9923, 205.6210),
        ("Naive Bayes", 0.9278, 0.9312, 0.9278, 0.9288, 0.8269, 0.9072, 0.8652, 0.9568, 125.7476),
    ],
    columns=[
        "model", "accuracy", "weightedPrecision", "weightedRecall", "f1",
        "negative_precision", "negative_recall", "negative_f1", "auc", "training_seconds",
    ],
)

# 03_modeling.ipynb: confusion-matrix counts (figures/phase3_confusion_matrices.png).
# Each model's counts add up to the 252,326 test reviews.
_CONFUSION = {
    "Baseline (always positive)": (0, 64_473, 0, 187_853),
    "Logistic Regression": (62_011, 2_462, 5_497, 182_356),
    "Logistic Regression (tuned)": (62_095, 2_378, 5_849, 182_004),
    "Naive Bayes": (58_489, 5_984, 12_245, 175_608),
}
MODEL_CONFUSION = pd.DataFrame(
    [
        row
        for model, (tn, fp, fn, tp) in _CONFUSION.items()
        for row in (
            (model, "Negative", "Negative", tn),
            (model, "Negative", "Positive", fp),
            (model, "Positive", "Negative", fn),
            (model, "Positive", "Positive", tp),
        )
    ],
    columns=["model", "true_class", "predicted_class", "count"],
)

# 03_modeling.ipynb: "Top 20 POSITIVE terms" / "Top 20 NEGATIVE terms" (coefficients printed to 3 decimals)
_POSITIVE_TERMS = [
    ("great", "word", 0.183), ("delicious", "word", 0.149), ("amazing", "word", 0.143),
    ("not disappointed", "word pair", 0.137), ("awesome", "word", 0.131), ("best", "word", 0.128),
    ("excellent", "word", 0.122), ("only complaint", "word pair", 0.118), ("four stars", "word pair", 0.116),
    ("highly recommend", "word pair", 0.115), ("never disappointed", "word pair", 0.114),
    ("star off", "word pair", 0.110), ("fantastic", "word", 0.107), ("definitely back", "word pair", 0.106),
    ("love", "word", 0.105), ("go wrong", "word pair", 0.103), ("friendly", "word", 0.103),
    ("only negative", "word pair", 0.101), ("definitely go", "word pair", 0.099), ("ask better", "word pair", 0.098),
]
_NEGATIVE_TERMS = [
    ("slowest", "word", -0.114), ("not impressed", "word pair", -0.112), ("not recommend", "word pair", -0.112),
    ("not back", "word pair", -0.108), ("two stars", "word pair", -0.108), ("worst", "word", -0.108),
    ("wanted love", "word pair", -0.106), ("not worth", "word pair", -0.105),
    ("very disappointed", "word pair", -0.105), ("mediocre", "word", -0.102), ("disappointing", "word", -0.102),
    ("overpriced", "word", -0.101), ("not good", "word pair", -0.100), ("meh", "word", -0.097),
    ("average best", "word pair", -0.096), ("not very", "word pair", -0.095), ("overrated", "word", -0.094),
    ("blandest", "word", -0.091), ("used love", "word pair", -0.091), ("terrible", "word", -0.091),
]
MODEL_TOP_TERMS = pd.DataFrame(
    [(*t, "positive") for t in _POSITIVE_TERMS] + [(*t, "negative") for t in _NEGATIVE_TERMS],
    columns=["term", "type", "coefficient", "direction"],
)

RECORDED_TABLES = {
    "yearly_stats": YEARLY_STATS,
    "city_stats": CITY_STATS,
    "category_stats": CATEGORY_STATS,
    "length_stats": LENGTH_STATS,
    "model_metrics": MODEL_METRICS,
    "model_confusion": MODEL_CONFUSION,
    "model_top_terms": MODEL_TOP_TERMS,
}

# Where each recorded table comes from, and whether it is the complete export.
RECORDED_META = {
    "yearly_stats": ("02_spark_processing.ipynb", True),
    "city_stats": ("02_spark_processing.ipynb", False),       # 15 of 50 rows were printed
    "category_stats": ("02_spark_processing.ipynb", False),   # 35 of 1,312 rows were printed
    "length_stats": ("02_spark_processing.ipynb", True),
    "model_metrics": ("03_modeling.ipynb", True),
    "model_confusion": ("03_modeling.ipynb", True),
    "model_top_terms": ("03_modeling.ipynb", True),
}
