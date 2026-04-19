import os
import time
from dotenv import load_dotenv
from llama_index.core import Document, SummaryIndex, Settings
from llama_index.core.node_parser import SentenceSplitter
from llama_index.llms.anthropic import Anthropic
from llama_index.core.llms import ChatMessage

# 1. Load Environment and Keys
load_dotenv()
my_key = os.getenv('ANTHROPIC_API_KEY')

llm = Anthropic(
    model="claude-sonnet-4-6", 
    api_key=my_key,
    temperature=0.2
)
Settings.llm = llm 

# 2. Document & Node Setup
with open("financial_text_example.txt") as ifp:
    text = ifp.read()

document = Document(
    text=text,
    metadata={"source": "financial_text_example.txt", "date": "2024-06-01"}
)

# Small chunks are good for granular policy rules
node_parser = SentenceSplitter(chunk_size=200, chunk_overlap=20)
nodes = node_parser.get_nodes_from_documents([document])

# 3. Indexing & Retrieval
index = SummaryIndex(nodes)
retriever = index.as_retriever()

# UPDATED QUERY: Ask something relevant to the financial document
user_query = "What are the Executive Director's spending limits and check-signing authorities?"
retrieved_nodes = retriever.retrieve(user_query)

# 4. Manual Generation with Context-Specific Prompts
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

# Adding retrieved context
for node in retrieved_nodes:
    messages.append(ChatMessage(role="system", content=f"CONTEXT FROM POLICY:\n{node.text}"))

# Adding the relevant user question
messages.append(ChatMessage(role="user", content=user_query))

# 5. Final Execution
response = llm.chat(messages)

print(f"--- Query: {user_query} ---")
print(f"--- Response using {llm.model} ---")
print(response.message.content)