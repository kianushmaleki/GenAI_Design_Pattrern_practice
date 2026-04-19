import os
import asyncio
from dotenv import load_dotenv
import time

from llama_index.core import Document, SummaryIndex, Settings
from llama_index.core.node_parser import SemanticSplitterNodeParser, SentenceSplitter
from llama_index.llms.anthropic import Anthropic
from llama_index.core.llms import ChatMessage
from llama_index.embeddings.openai import OpenAIEmbedding

chunking_strategy = "semantic" # or "simple"

load_dotenv()
my_key = os.getenv('ANTHROPIC_API_KEY')
MODEL_ID = "claude-sonnet-4-6"
model = Anthropic(
    model=MODEL_ID,
    api_key=my_key,
    temperature=0.8
)
Settings.llm = model

embed_model = OpenAIEmbedding(api_key=os.getenv('OPENAI_API_KEY'))
Settings.embed_model = embed_model

with open("financial_text_example.txt", "r") as ifp:
    text_content = ifp.read()

print("Original Document Text:")
print(text_content[:500])



document = Document(
    text=text_content,
    metadata={
        "source": "financial_text_example.txt",
        "date_processed": time.strftime("%Y-%m-%d"),
        "document_type": "Financial Policy"
    }
)

# simple chunking strategy - split by sentences and create nodes
if chunking_strategy == "simple":
    node_parser = SentenceSplitter(chunk_size=200, chunk_overlap=20)
elif chunking_strategy == "semantic":
    # 3. SEMANTIC CHUNKING
    # The splitter looks for gaps in meaning rather than character counts
    node_parser = SemanticSplitterNodeParser(
        buffer_size=1,          # Number of sentences to group for comparison
        breakpoint_percentile_threshold=95, # Higher = fewer, larger chunks
        embed_model=embed_model
    )
else:    raise ValueError("Invalid chunking strategy. Choose 'simple' or 'semantic'.")

# This may take a moment as it calls the Embedding API for each sentence
nodes = node_parser.get_nodes_from_documents([document])



for i, node in enumerate(nodes):
    node.id_ = f"financial_policy_chunk_{i}"

index = SummaryIndex(nodes) # organizes the library of nodes and their relationships
retriever = index.as_retriever() # this is a librarian who can find the relevant nodes based on a query

user_query = "What are the Executive Director's spending limits and check-signing authorities?"
retrieved_nodes = retriever.retrieve(user_query) # naive retrieval based on similarity

messages = [
    ChatMessage(
        role="system", 
        content=(
            "You are a financial policy assistant. Use the provided context from the "
            "Nonprofit Financial Policy to answer the user's question accurately. "
            "If the information is not in the context, state that you do not know."
        )
    )
]


if not retrieved_nodes:
    print("Warning: No relevant context found in the index.")

for node in retrieved_nodes:
    messages.append(ChatMessage(role="system", content=f"CONTEXT FROM POLICY:\n{node.text}"))

messages.append(ChatMessage(role="user", content=user_query))

# The final step to get your answer
response = model.chat(messages)
print(response.message.content)
