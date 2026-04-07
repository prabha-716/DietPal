# app.py — DietPal Flask Server
# Combines: Gemini RAG (16k dataset) + Naive Bayes ML model (fallback)

from flask import Flask, request, jsonify, render_template
import os

# ── Import your existing ML model ──
from model import load_model, predict_ingredient, train_model

# ── Import RAG engine ──
from rag_engine import rag, build_index

app = Flask(__name__)

# Load ML model (train if not saved)
try:
    ml_model, vectorizer = load_model()
    print("✅ ML model loaded.")
except:
    print("🔁 Training ML model...")
    ml_model, vectorizer = train_model()


# ─────────────────────────────────────────────
# /chat  — main endpoint
# ─────────────────────────────────────────────
@app.route('/chat', methods=['POST'])
def chat():
    body = request.get_json()
    query = body.get('query', '').strip()
    diet  = body.get('diet', 'diabetic').strip().lower()

    if not query:
        return jsonify({"found": False, "message": "Please enter a query."})

    # ── Try RAG first (uses 16k dataset) ──
    if rag.index is not None:
        result = rag.analyze(query, diet)

        # Enhance with ML model flags on retrieved ingredients
        if result.get("found"):
            ingredients_text = result.get("harmful_ingredients", [])
            ml_flags = []
            for ing in ingredients_text:
                label, conf = predict_ingredient(ing, ml_model, vectorizer)
                if label == 1 and conf >= 70:
                    ml_flags.append({"ingredient": ing, "confidence": conf})
            result["ml_flags"] = ml_flags
        return jsonify(result)

    # ── Fallback: ML-only mode (no RAG index built yet) ──
    # Naively treat the query itself as an ingredient list
    words = query.lower().split()
    harmful = []
    for word in words:
        label, conf = predict_ingredient(word, ml_model, vectorizer)
        if label == 1 and conf >= 65:
            harmful.append({"ingredient": word, "confidence": conf})

    return jsonify({
        "found":               True,
        "product":             query,
        "brand":               "Unknown",
        "diet":                diet,
        "is_safe":             len(harmful) == 0,
        "health_score":        max(0, 100 - len(harmful) * 15),
        "harmful_ingredients": [h["ingredient"] for h in harmful],
        "allergens":           [],
        "ml_flags":            harmful,
        "rag_summary":         "RAG index not built yet. Using ML model only.",
        "brand_avg_score":     70,
    })


# ─────────────────────────────────────────────
# /build-index  — one-time index builder
# POST { "csv_path": "data/ingredients.csv" }
# ─────────────────────────────────────────────
@app.route('/build-index', methods=['POST'])
def build():
    body = request.get_json()
    csv_path = body.get("csv_path", "data/ingredients.csv")
    if not os.path.exists(csv_path):
        return jsonify({"error": f"File not found: {csv_path}"}), 400
    try:
        build_index(csv_path)
        rag._load()   # reload into memory
        return jsonify({"status": "ok", "message": "Index built successfully."})
    except Exception as e:
        return jsonify({"error": str(e)}), 500


# ─────────────────────────────────────────────
# /brands  — sidebar brand rankings
# ─────────────────────────────────────────────
@app.route('/brands')
def brands():
    # If RAG is loaded, derive brand scores from chunks
    if rag.chunks:
        from collections import defaultdict
        brand_scores = defaultdict(list)
        for c in rag.chunks:
            try:
                score = int(float(c.get("score", 0)))
                if score > 0:
                    brand_scores[c["brand"]].append(score)
            except:
                pass
        ranked = sorted(
            [{"brand": b, "score": round(sum(s) / len(s))} for b, s in brand_scores.items() if s],
            key=lambda x: x["score"], reverse=True
        )[:10]
        return jsonify({"brands": ranked})

    # Fallback static list
    return jsonify({"brands": [
        {"brand": "Quaker", "score": 82},
        {"brand": "Silk", "score": 78},
        {"brand": "Tropicana", "score": 74},
        {"brand": "Lay's", "score": 55},
        {"brand": "Nabisco", "score": 48},
        {"brand": "Nestlé", "score": 45},
    ]})


@app.route('/')
def index():
    return render_template('index.html')


if __name__ == '__main__':
    app.run(debug=True, port=5000)