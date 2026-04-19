import os
import json
import re
from treelib import Tree
from llama_index.llms.anthropic import Anthropic
from dotenv import load_dotenv

load_dotenv()

llm = Anthropic(model="claude-sonnet-4-6", api_key=os.getenv('ANTHROPIC_API_KEY'))
tree = Tree()
tree.create_node("Goal: Solve financial allocation", "root")

PROBLEM = "A nonprofit has $50k. $20k is restricted for tech, $30k is general. Need to hire $40k dev."

def extract_json(text):
    match = re.search(r'\{.*\}', text, re.DOTALL)
    return match.group(0) if match else text

# --- STEP 1: GENERATE ---
propose_prompt = (
    f"PROBLEM: {PROBLEM}\n"
    "TASK: Propose 3 distinct strategies (A, B, C) to solve this. Keep each to one sentence."
)
proposals = llm.complete(propose_prompt).text

# --- STEP 2: EVALUATE ALL PATHS (The Scorer) ---
# We force Claude to provide a score for every single path
eval_prompt = (
    f"PROBLEM: {PROBLEM}\n\nSTRATEGIES:\n{proposals}\n\n"
    "TASK: Evaluate all strategies. Return ONLY a JSON object with scores (1-10):\n"
    '{"scores": {"A": 8, "B": 5, "C": 3}, "winner": "A", "reason": "Explanation"}'
)
eval_raw = llm.complete(eval_prompt).text

try:
    decision = json.loads(extract_json(eval_raw))
    scores = decision["scores"]
    winner = decision["winner"].upper()
except:
    scores = {"A": 0, "B": 0, "C": 0}
    winner = "A"

# --- STEP 3: VISUALIZE WITH SCORES ---
for letter in ['A', 'B', 'C']:
    score = scores.get(letter, 0)
    node_id = f"path_{letter}"
    
    # We add the score directly to the tag for visibility
    status_icon = "✅" if letter == winner else "❌"
    label = f"Strategy {letter} [Score: {score}/10] {status_icon}"
    
    tree.create_node(label, node_id, parent="root")

# --- STEP 4: EXPAND ONLY THE WINNER ---
expand_prompt = f"Given strategy {winner}, provide a one-sentence implementation step."
next_step = llm.complete(expand_prompt).text
tree.create_node(f"Action: {next_step}", "final", parent=f"path_{winner}")

print("\n--- Tree of Thoughts with Evaluation Scores ---")
tree.show()