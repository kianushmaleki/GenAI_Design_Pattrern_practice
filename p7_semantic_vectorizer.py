import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from sentence_transformers import SentenceTransformer

def visualize_similarity(chunks, matrix, title):
    plt.figure(figsize=(10, 6))
    sns.heatmap(cosine_similarity(matrix), annot=True, cmap='Blues', 
                xticklabels=chunks, yticklabels=chunks)
    plt.title(title)
    plt.xticks(rotation=45, ha='right')
    plt.tight_layout()
    plt.show()

# The Sentences
chunks = [
    "I really enjoyed the film we watched last night",
    "The movie was excellent",
    "I didn't like the documentary",
    "The cinematic experience was remarkable"
]

# 1. KEYWORD SEARCH (CountVectorizer)
# Counts exact word occurrences.
kv_model = CountVectorizer()
kv_matrix = kv_model.fit_transform(chunks).toarray()
visualize_similarity(chunks, kv_matrix, "Keyword-based Similarity")

# 2. SEMANTIC SEARCH (SentenceTransformer)
# Converts text into mathematical 'meanings'.
st_model = SentenceTransformer('all-MiniLM-L6-v2')
st_matrix = st_model.encode(chunks)
visualize_similarity(chunks, st_matrix, "Embedding-based Similarity")