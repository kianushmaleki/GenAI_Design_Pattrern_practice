import os
import time
import asyncio
from dotenv import load_dotenv

# LlamaIndex Imports
from llama_index.core import Document, SummaryIndex, Settings
from llama_index.core.node_parser import SemanticSplitterNodeParser, SentenceSplitter
from llama_index.llms.anthropic import Anthropic
from llama_index.embeddings.openai import OpenAIEmbedding
from llama_index.core.llms import ChatMessage

# Visualization Imports
import matplotlib.pyplot as plt
import seaborn as sns
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity

# ==========================================
# 1. SETUP & CONFIGURATION
# ==========================================
load_dotenv()

# Strategy Toggle: "simple" or "semantic"
chunking_strategy = "semantic" 

# Initialize Models
# Note: Ensure OPENAI_API_KEY and ANTHROPIC_API_KEY are in your .env
MODEL_ID = "claude-sonnet-4-6" 

llm = Anthropic(
    model=MODEL_ID, 
    api_key=os.getenv('ANTHROPIC_API_KEY'), 
    temperature=0.2 # Lower temperature for factual policy accuracy
)

embed_model = OpenAIEmbedding(api_key=os.getenv('OPENAI_API_KEY'))

# Global Settings
Settings.llm = llm
Settings.embed_model = embed_model

# ==========================================
# 2. VISUALIZATION FUNCTION
# ==========================================
def visualize_similarity(chunks, matrix, title):
    """Generates a heatmap of cosine similarity between text chunks."""
    plt.figure(figsize=(12, 8))
    # Calculate similarity from the embedding matrix
    sim_matrix = cosine_similarity(matrix)
    
    sns.heatmap(sim_matrix, annot=True, cmap='Blues', 
                xticklabels=[c[:30] + "..." for c in chunks], 
                yticklabels=[c[:30] + "..." for c in chunks])
    
    plt.title(title)
    plt.xticks(rotation=45, ha='right')
    plt.tight_layout()
    plt.show()

# ==========================================
# 3. DOCUMENT LOADING & CHUNKING
# ==========================================
# Load your financial text
try:
    with open("financial_text_example.txt", "r") as ifp:
        text_content = ifp.read()
except FileNotFoundError:
    # Fallback for testing if file doesn't exist
    text_content = "Executive Director spending limit is $5,000. All checks over $1,000 require two signatures. Board approval is needed for loans."

document = Document(
    text=text_content,
    metadata={
        "source": "financial_text_example.txt",
        "date_processed": time.strftime("%Y-%m-%d"),
        "document_type": "Financial Policy"
    }
)

# Apply Strategy
if chunking_strategy == "simple":
    node_parser = SentenceSplitter(chunk_size=200, chunk_overlap=20)
elif chunking_strategy == "semantic":
    node_parser = SemanticSplitterNodeParser(
        buffer_size=1,
        breakpoint_percentile_threshold=95,
        embed_model=embed_model
    )
else:
    raise ValueError("Invalid chunking strategy.")

# Generate Nodes
nodes = node_parser.get_nodes_from_documents([document])

# Manually assign custom IDs for tracking
for i, node in enumerate(nodes):
    node.id_ = f"financial_policy_chunk_{i}"

print(f"✅ Created {len(nodes)} nodes using {chunking_strategy} strategy.")

# ==========================================
# 4. VECTOR VISUALIZATION
# ==========================================
# We use a local model for the visualization matrix to keep it fast
vis_model = SentenceTransformer('all-MiniLM-L6-v2')
node_texts = [n.get_content() for n in nodes]

# Visualize (Limited to first 10 for clarity)
sample_limit = 10
visualize_similarity(
    node_texts[:sample_limit], 
    vis_model.encode(node_texts[:sample_limit]), 
    f"Semantic Similarity Heatmap ({chunking_strategy.capitalize()})"
)

# ==========================================
# 5. INDEXING & RETRIEVAL (RAG)
# ==========================================
index = SummaryIndex(nodes)
retriever = index.as_retriever()

user_query = "What are the Executive Director's spending limits and check-signing authorities?"
retrieved_nodes = retriever.retrieve(user_query)

# ==========================================
# 6. CHAT GENERATION (Claude 4.6)
# ==========================================
messages = [
    ChatMessage(
        role="system", 
        content=(
            "You are a financial policy assistant. Use the provided context "
            "to answer the question accurately. If the info is missing, say you don't know."
        )
    )
]

# Add retrieved context as system messages
for node in retrieved_nodes:
    messages.append(ChatMessage(role="system", content=f"CONTEXT:\n{node.text}"))

# Add the mandatory final User message
messages.append(ChatMessage(role="user", content=user_query))

# Call Claude
print("\n🤖 Claude is thinking...")
response = llm.chat(messages)

print("\n" + "="*50)
print(f"QUERY: {user_query}")
print("="*50)
print(f"ANSWER:\n{response.message.content}")