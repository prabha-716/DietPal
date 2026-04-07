# rag_engine.py — RAG with Gemini Embeddings + FAISS
# Handles 16,000+ row ingredient datasets efficiently
#
# SETUP:
#   pip install google-generativeai faiss-cpu pandas numpy flask
#   Set GEMINI_API_KEY in your environment or .env file

import os
import json
import pickle
import numpy as np
import pandas as pd
import google.generativeai as genai

# ─────────────────────────────────────────────
# CONFIG
# ─────────────────────────────────────────────
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "YOUR_GEMINI_API_KEY_HERE")
genai.configure(api_key=GEMINI_API_KEY)

EMBED_MODEL = "models/text-embedding-004"   # Gemini embedding model
CHAT_MODEL  = "gemini-1.5-flash"            # Gemini chat model (fast + cheap)

INDEX_PATH  = "rag_files/faiss_index.pkl"
CHUNKS_PATH = "rag_files/chunks.json"


# ─────────────────────────────────────────────
# STEP 1: Load & Chunk Your Dataset
# ─────────────────────────────────────────────
# Expected CSV format (any column names work — we auto-detect):
#
#   product_name | brand | ingredients | diet_tags | health_score
#   -------------|-------|-------------|-----------|-------------
#   Oreo         | Nabisco | Sugar, Flour... | diabetic:unsafe | 35
#
# The function below is flexible — edit column mappings to match your CSV.

def load_dataset(csv_path: str) -> list[dict]:
    """Load CSV dataset and convert rows to text chunks for embedding."""
    df = pd.read_csv(csv_path)
    df.columns = [c.strip().lower().replace(" ", "_") for c in df.columns]

    # Auto-detect common column name patterns
    col = lambda *names: next((n for n in names if n in df.columns), None)

    product_col    = col("product_name", "product", "name", "food_name")
    brand_col      = col("brand", "brand_name", "manufacturer")
    ingredient_col = col("ingredients", "ingredient_list", "ingredients_text")
    diet_col       = col("diet_tags", "diet", "dietary_info", "tags")
    score_col      = col("health_score", "score", "rating")

    chunks = []
    for _, row in df.iterrows():
        product    = str(row[product_col])    if product_col    else "Unknown"
        brand      = str(row[brand_col])      if brand_col      else "Unknown"
        ingredients = str(row[ingredient_col]) if ingredient_col else ""
        diet_info  = str(row[diet_col])       if diet_col       else ""
        score      = str(row[score_col])      if score_col      else "N/A"

        # Build a rich text chunk that captures all info for semantic search
        text = (
            f"Product: {product}\n"
            f"Brand: {brand}\n"
            f"Ingredients: {ingredients}\n"
            f"Diet Info: {diet_info}\n"
            f"Health Score: {score}"
        )

        chunks.append({
            "text":        text,
            "product":     product,
            "brand":       brand,
            "ingredients": ingredients,
            "diet_info":   diet_info,
            "score":       score,
        })

    print(f"✅ Loaded {len(chunks)} product chunks from dataset.")
    return chunks


# ─────────────────────────────────────────────
# STEP 2: Embed Chunks with Gemini (batch)
# ─────────────────────────────────────────────
def embed_texts(texts: list[str], task_type="RETRIEVAL_DOCUMENT") -> np.ndarray:
    """Call Gemini Embedding API. Batches 100 at a time (API limit)."""
    all_embeddings = []
    batch_size = 100

    for i in range(0, len(texts), batch_size):
        batch = texts[i:i + batch_size]
        result = genai.embed_content(
            model=EMBED_MODEL,
            content=batch,
            task_type=task_type,
        )
        all_embeddings.extend(result["embedding"])
        print(f"  Embedded batch {i // batch_size + 1}/{(len(texts) + batch_size - 1) // batch_size}")

    return np.array(all_embeddings, dtype="float32")


# ─────────────────────────────────────────────
# STEP 3: Build FAISS Index
# ─────────────────────────────────────────────
def build_index(csv_path: str):
    """Build FAISS vector index from CSV dataset. Run once."""
    try:
        import faiss
    except ImportError:
        raise ImportError("Run: pip install faiss-cpu")

    os.makedirs("rag_files", exist_ok=True)

    chunks = load_dataset(csv_path)
    texts = [c["text"] for c in chunks]

    print("📡 Embedding chunks with Gemini...")
    embeddings = embed_texts(texts)

    dim = embeddings.shape[1]
    index = faiss.IndexFlatIP(dim)          # Inner Product = cosine similarity (on normalized vecs)
    faiss.normalize_L2(embeddings)
    index.add(embeddings)

    # Save index and chunks
    with open(INDEX_PATH, "wb") as f:
        pickle.dump(index, f)
    with open(CHUNKS_PATH, "w") as f:
        json.dump(chunks, f, indent=2)

    print(f"✅ Index built: {len(chunks)} vectors saved to {INDEX_PATH}")


# ─────────────────────────────────────────────
# STEP 4: RAG Engine Class
# ─────────────────────────────────────────────
class DietRAG:
    def __init__(self):
        self.index = None
        self.chunks = []
        self._load()

    def _load(self):
        """Load FAISS index and chunks from disk."""
        if not os.path.exists(INDEX_PATH) or not os.path.exists(CHUNKS_PATH):
            print("⚠️  RAG index not found. Run build_index('your_data.csv') first.")
            return
        try:
            import faiss
            with open(INDEX_PATH, "rb") as f:
                self.index = pickle.load(f)
            with open(CHUNKS_PATH) as f:
                self.chunks = json.load(f)
            print(f"✅ RAG loaded: {len(self.chunks)} products indexed.")
        except Exception as e:
            print(f"❌ RAG load error: {e}")

    def retrieve(self, query: str, top_k: int = 5) -> list[dict]:
        """Semantic search: find top_k most relevant product chunks."""
        if self.index is None:
            return []

        import faiss
        q_embed = embed_texts([query], task_type="RETRIEVAL_QUERY")
        faiss.normalize_L2(q_embed)

        distances, indices = self.index.search(q_embed, top_k)
        results = []
        for idx, score in zip(indices[0], distances[0]):
            if idx < len(self.chunks):
                chunk = dict(self.chunks[idx])
                chunk["relevance"] = round(float(score), 3)
                results.append(chunk)
        return results

    def answer(self, query: str, diet: str, retrieved: list[dict]) -> str:
        """Feed retrieved chunks + query into Gemini for a grounded answer."""
        if not retrieved:
            return "I couldn't find relevant data for this product in my knowledge base."

        context = "\n\n---\n".join([c["text"] for c in retrieved[:3]])

        prompt = f"""You are DietPal, a helpful food safety assistant.

A user is asking: "{query}"
Their active diet filter is: {diet}

Here is relevant product data from the database:
{context}

Answer in 2-3 short sentences. Be direct and specific:
- Is this product safe for the stated diet?
- Which specific ingredients are concerning (if any)?
- Any allergen warnings?

Do not repeat the full ingredient list. Be concise and helpful."""

        model = genai.GenerativeModel(CHAT_MODEL)
        response = model.generate_content(prompt)
        return response.text.strip()

    def analyze(self, query: str, diet: str) -> dict:
        """Full RAG pipeline: retrieve → answer → return structured result."""
        retrieved = self.retrieve(query)

        if not retrieved:
            return {
                "found": False,
                "message": "I couldn't find that product in my database. Try checking the label or rephrasing."
            }

        top = retrieved[0]
        rag_summary = self.answer(query, diet, retrieved)

        # Basic harmful ingredient detection from retrieved data
        harmful_keywords = {
            "diabetic":    ["sugar", "corn syrup", "fructose", "dextrose", "maltodextrin", "honey", "sucrose"],
            "vegan":       ["milk", "egg", "gelatin", "honey", "butter", "cream", "lactose", "casein"],
            "gluten-free": ["wheat", "barley", "rye", "gluten", "malt", "spelt", "semolina"],
            "keto":        ["sugar", "corn syrup", "wheat flour", "rice", "potato", "oat", "maltodextrin"],
        }

        ingredients_text = top.get("ingredients", "").lower()
        watch_list = harmful_keywords.get(diet, [])
        harmful_found = [k for k in watch_list if k in ingredients_text]
        is_safe = len(harmful_found) == 0

        # Parse score
        try:
            score = int(float(top.get("score", 50)))
        except:
            score = 50

        return {
            "found":               True,
            "product":             top["product"],
            "brand":               top["brand"],
            "diet":                diet,
            "is_safe":             is_safe,
            "health_score":        score,
            "harmful_ingredients": harmful_found,
            "allergens":           [],          # extend with your allergen column
            "ml_flags":            [],          # your existing ML model can still add these
            "rag_summary":         rag_summary,
            "brand_avg_score":     score,       # replace with actual brand avg if available
        }


# ─────────────────────────────────────────────
# Singleton instance (import from app.py)
# ─────────────────────────────────────────────
rag = DietRAG()