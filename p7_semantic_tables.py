import os
import chromadb
import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer
from sklearn.preprocessing import StandardScaler

# --- 1. SETUP & MODELS ---
# Using a lightweight model for speed and compatibility
model = SentenceTransformer('all-MiniLM-L6-v2')
client = chromadb.Client()
scaler = StandardScaler()

# --- 2. SAMPLE DATA ---
products = [
    {
        'product_id': 1,
        'name': 'Gaming Laptop Pro',
        'description': 'High-performance gaming laptop with RTX 3080, 32GB RAM, and 1TB SSD',
        'category': 'Electronics',
        'price': 2499.99,
        'rating': 4.8,
        'review_count': 156,
        'in_stock': True
    },
    {
        'product_id': 2,
        'name': 'Wireless Noise-Cancelling Headphones',
        'description': 'Premium wireless headphones with active noise cancellation',
        'category': 'Electronics',
        'price': 349.99,
        'rating': 4.6,
        'review_count': 243,
        'in_stock': True
    },
    {
        'product_id': 3,
        'name': 'Smart Home Security Camera',
        'description': '1080p HD security camera with night vision',
        'category': 'Smart Home',
        'price': 79.99,
        'rating': 4.3,
        'review_count': 89,
        'in_stock': False
    },
    {
        'product_id': 4,
        'name': 'Organic Coffee Beans',
        'description': 'Fair-trade organic coffee beans, medium roast, 1kg bag',
        'category': 'Food & Beverages',
        'price': 24.99,
        'rating': 4.7,
        'review_count': 312,
        'in_stock': True
    }
]

# --- 3. LOGIC FUNCTIONS ---
def process_and_store(dataframe):
    """Processes table data into hybrid embeddings and stores in ChromaDB."""
    
    # Text Processing (Name + Desc + Category)
    text_list = (dataframe['name'] + " " + dataframe['description'] + " " + dataframe['category']).tolist()
    text_embeds = model.encode(text_list)

    # Numeric Processing (Scaling to a shared range)
    numeric_features = dataframe[['price', 'rating', 'review_count']]
    numeric_data = scaler.fit_transform(numeric_features)

    # Boolean Processing
    binary_data = dataframe[['in_stock']].astype(int).values

    # Concatenate all into a single 'Hybrid Vector'
    hybrid_vectors = np.hstack([text_embeds, numeric_data, binary_data])

    # Initialize ChromaDB Collection
    collection = client.get_or_create_collection("product_catalog")

    # Add data to the vector database
    collection.add(
        ids=[str(i) for i in dataframe['product_id']],
        embeddings=hybrid_vectors.tolist(),
        metadatas=dataframe.to_dict('records')
    )
    
    return collection, hybrid_vectors

# --- 4. EXECUTION ---
# Create DataFrame
df = pd.DataFrame(products)

# Run the processing pipeline
collection, hybrid_vectors = process_and_store(df)

# Example Query: Search for affordable items (metadata filter)
# We use a zero-vector here just to demonstrate the metadata filtering logic
results = collection.query(
    query_embeddings=[np.zeros(hybrid_vectors.shape[1]).tolist()],
    n_results=2,
    where={"price": {"$lt": 100.0}}
)

# --- 5. PRINT RESULTS ---
print("\n--- Items found under $100 ---")
for i, name in enumerate(results['metadatas'][0]):
    print(f"Result {i+1}: {name['name']} - ${name['price']}")