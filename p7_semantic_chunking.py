import os
import time
from dotenv import load_dotenv
from llama_index.core import Document, SummaryIndex, Settings
from llama_index.core.node_parser import SentenceSplitter
from llama_index.llms.anthropic import Anthropic
from llama_index.core.llms import ChatMessage

# ==========================================
# 1. SETUP & CONFIGURATION
# ==========================================
load_dotenv()
my_key = os.getenv('ANTHROPIC_API_KEY')

# Model ID for April 2026
MODEL_ID = "claude-sonnet-4-6"

llm = Anthropic(
    model=MODEL_ID,
    api_key=my_key,
    temperature=0.2
)

# Set global settings so indexers know which LLM to use
Settings.llm = llm 

# ==========================================
# 2. DOCUMENT LOADING & CHUNKING
# ==========================================
# Read your financial policy file
with open("financial_text_example.txt", "r") as ifp:
    text_content = ifp.read()

# Create the Document object with metadata
document = Document(
    text=text_content,
    metadata={
        "source": "financial_text_example.txt",
        "date_processed": time.strftime("%Y-%m-%d"),
        "document_type": "Financial Policy"
    }
)

# Split text into logical chunks (Nodes)
# We use 200 characters to ensure rules stay together
node_parser = SentenceSplitter(chunk_size=200, chunk_overlap=20)
nodes = node_parser.get_nodes_from_documents([document])

# ==========================================
# 3. INDEXING & RETRIEVAL
# ==========================================
# SummaryIndex is highly reliable for Python 3.14+
index = SummaryIndex(nodes)
retriever = index.as_retriever()

# The question you want to ask the document
user_query = "What are the Executive Director's spending limits and check-signing authorities?"
retrieved_nodes = retriever.retrieve(user_query)

# ==========================================
# 4. GENERATION (RAG)
# ==========================================
# Prepare the conversation for Claude
messages = [
    ChatMessage(
        role="system", 
        content=(
            "You are a professional financial assistant. Use the following "
            "policy context to answer the user's question accurately."
        )
    )
]

# Add the retrieved context pieces to the prompt
for node in retrieved_nodes:
    messages.append(
        ChatMessage(role="system", content=f"POLICY CONTEXT:\n{node.text}")
    )

# Add the final user query
messages.append(ChatMessage(role="user", content=user_query))

# Execute the chat
response = llm.chat(messages)

# ==========================================
# 5. OUTPUT
# ==========================================
print(f"--- ANALYZING: {document.metadata['source']} ---")
print(f"--- QUERY: {user_query} ---\n")
print(response.message.content)