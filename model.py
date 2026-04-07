# model.py - ML Model for DietPal
# Trains a Naive Bayes classifier to classify ingredients as "safe" or "harmful"
# Uses CountVectorizer for simple NLP feature extraction

from sklearn.naive_bayes import MultinomialNB
from sklearn.feature_extraction.text import CountVectorizer
import pickle
import os

# ─────────────────────────────────────────────
# TRAINING DATA
# Each ingredient string is labeled 0 (safe) or 1 (harmful)
# ─────────────────────────────────────────────
TRAINING_INGREDIENTS = [
    # Harmful ingredients (label = 1)
    ("sugar", 1),
    ("high fructose corn syrup", 1),
    ("corn syrup", 1),
    ("glucose", 1),
    ("fructose", 1),
    ("dextrose", 1),
    ("maltodextrin", 1),
    ("sucrose", 1),
    ("wheat flour", 1),
    ("enriched wheat flour", 1),
    ("barley malt", 1),
    ("rye flour", 1),
    ("gluten", 1),
    ("milk", 1),
    ("nonfat milk", 1),
    ("whole milk", 1),
    ("milk fat", 1),
    ("lactose", 1),
    ("egg whites", 1),
    ("eggs", 1),
    ("gelatin", 1),
    ("honey", 1),
    ("butter", 1),
    ("cream", 1),
    ("palm oil", 1),
    ("hydrogenated oil", 1),
    ("artificial flavors", 1),
    ("red 40", 1),
    ("yellow 5", 1),
    ("sodium nitrate", 1),
    ("monosodium glutamate", 1),
    ("calcium propionate", 1),
    ("brown sugar syrup", 1),
    ("corn starch syrup", 1),

    # Safe ingredients (label = 0)
    ("water", 0),
    ("salt", 0),
    ("potatoes", 0),
    ("almonds", 0),
    ("oats", 0),
    ("whole grain oats", 0),
    ("orange juice", 0),
    ("tomato concentrate", 0),
    ("soybeans", 0),
    ("calcium sulfate", 0),
    ("vinegar", 0),
    ("citric acid", 0),
    ("ascorbic acid", 0),
    ("vitamin d", 0),
    ("iron", 0),
    ("zinc", 0),
    ("riboflavin", 0),
    ("natural flavor", 0),
    ("sea salt", 0),
    ("canola oil", 0),
    ("sunflower oil", 0),
    ("olive oil", 0),
    ("garlic powder", 0),
    ("onion powder", 0),
    ("spices", 0),
    ("yeast extract", 0),
    ("potassium citrate", 0),
    ("vegetable oil", 0),
    ("soybean oil", 0),
    ("niacinamide", 0),
    ("folic acid", 0),
    ("rice flour", 0),
]

def train_model():
    """Train and save the Naive Bayes ingredient classifier."""
    texts = [item[0] for item in TRAINING_INGREDIENTS]
    labels = [item[1] for item in TRAINING_INGREDIENTS]

    # CountVectorizer converts text into word count vectors
    vectorizer = CountVectorizer(ngram_range=(1, 2))  # unigrams + bigrams
    X = vectorizer.fit_transform(texts)

    # Multinomial Naive Bayes — fast and effective for text classification
    model = MultinomialNB()
    model.fit(X, labels)

    # Save model and vectorizer to disk
    os.makedirs("model_files", exist_ok=True)
    with open("model_files/model.pkl", "wb") as f:
        pickle.dump(model, f)
    with open("model_files/vectorizer.pkl", "wb") as f:
        pickle.dump(vectorizer, f)

    print("✅ Model trained and saved.")
    return model, vectorizer


def load_model():
    """Load the saved model and vectorizer."""
    with open("model_files/model.pkl", "rb") as f:
        model = pickle.load(f)
    with open("model_files/vectorizer.pkl", "rb") as f:
        vectorizer = pickle.load(f)
    return model, vectorizer


def predict_ingredient(ingredient_text, model, vectorizer):
    """
    Predict whether a single ingredient is harmful (1) or safe (0).
    Returns: (label, confidence_percent)
    """
    X = vectorizer.transform([ingredient_text.lower()])
    pred = model.predict(X)[0]
    proba = model.predict_proba(X)[0]
    confidence = round(max(proba) * 100, 1)
    return pred, confidence


if __name__ == "__main__":
    # Run this file directly to retrain the model
    model, vectorizer = train_model()
    # Quick test
    tests = ["sugar", "water", "high fructose corn syrup", "oats", "gelatin"]
    for t in tests:
        label, conf = predict_ingredient(t, model, vectorizer)
        status = "⚠️  HARMFUL" if label == 1 else "✅ SAFE"
        print(f"  {t:35s} → {status}  ({conf}% confidence)")
