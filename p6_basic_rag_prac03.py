import os
import time
import chromadb
from dotenv import load_dotenv

# LlamaIndex Imports
from llama_index.core import Document, VectorStoreIndex, Settings, StorageContext
from llama_index.core.node_parser import SemanticSplitterNodeParser, SentenceSplitter
from llama_index.vector_stores.chroma import ChromaVectorStore
from llama_index.llms.anthropic import Anthropic
from llama_index.embeddings.openai import OpenAIEmbedding
from llama_index.core.llms import ChatMessage
from llama_index.core.vector_stores import MetadataFilters, ExactMatchFilter

# 1. SETUP
load_dotenv()
llm = Anthropic(model="claude-sonnet-4-6", api_key=os.getenv('ANTHROPIC_API_KEY'))
embed_model = OpenAIEmbedding(api_key=os.getenv('OPENAI_API_KEY'))

Settings.llm = llm
Settings.embed_model = embed_model

# 2. INITIALIZE CHROMADB (The Hybrid Store)
db = chromadb.PersistentClient(path="./chroma_db")
chroma_collection = db.get_or_create_collection("financial_policies")
vector_store = ChromaVectorStore(chroma_collection=chroma_collection)
storage_context = StorageContext.from_defaults(vector_store=vector_store)

# 3. DOCUMENT & CHUNKING
with open("financial_text_example.txt", "r") as ifp:
    text_content = ifp.read()

# Metadata here acts like the "Numeric/Category" columns in your product example
document = Document(
    text=text_content,
    metadata={
        "source": "financial_text_example.txt",
        "doc_type": "policy",
        "priority_level": 5  # Example of a numeric feature
    }
)

node_parser = SemanticSplitterNodeParser(buffer_size=1, embed_model=embed_model)
nodes = node_parser.get_nodes_from_documents([document])

# 4. INDEXING (Hybrid Vector Creation)
# This handles the np.hstack equivalent internally by linking text vectors to metadata
index = VectorStoreIndex(
    nodes, 
    storage_context=storage_context,
    show_progress=True
)

# 5. HYBRID RETRIEVAL (Text Search + Metadata Filter)
# Here we search for the query BUT only in 'policy' documents
filters = MetadataFilters(
    filters=[ExactMatchFilter(key="doc_type", value="policy")]
)

retriever = index.as_retriever(
    similarity_top_k=3, 
    filters=filters
)

user_query = "What are the Executive Director's spending limits?"
retrieved_nodes = retriever.retrieve(user_query)

# 6. GENERATION
messages = [ChatMessage(role="system", content="Answer using the provided context.")]
for node in retrieved_nodes:
    messages.append(ChatMessage(role="system", content=f"CONTEXT: {node.text}"))
messages.append(ChatMessage(role="user", content=user_query))

response = llm.chat(messages)
print(f"ANSWER: {response.message.content}")