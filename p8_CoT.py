import os
from dotenv import load_dotenv
from llama_index.core import Document, SummaryIndex, Settings
from llama_index.core.node_parser import SentenceSplitter
from llama_index.llms.anthropic import Anthropic

# 1. INITIALIZE CLAUDE 4.6
load_dotenv()
llm = Anthropic(model="claude-sonnet-4-6", api_key=os.getenv('ANTHROPIC_API_KEY'))
Settings.llm = llm 

# 2. INGEST & CHUNK (Semantic Structure)
# We split by logical sentences to keep context intact
with open("financial_text_example.txt") as f:
    doc = Document(text=f.read(), metadata={"source": "fin_policy_2026"})

nodes = SentenceSplitter(chunk_size=250, chunk_overlap=25).get_nodes_from_documents([doc])

# 3. INDEX & RETRIEVE (RAG Logic)
index = SummaryIndex(nodes)
query_engine = index.as_query_engine(similarity_top_k=3)

# 4. EXECUTE
response = query_engine.query("What is the protocol for contracts exceeding $15,000?")
print(f"Claude's Analysis:\n{response}")