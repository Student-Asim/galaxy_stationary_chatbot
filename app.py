import os
import sys
from fastapi import FastAPI
from pydantic import BaseModel
from dotenv import load_dotenv

# LLM provider
from langchain_google_genai import ChatGoogleGenerativeAI

# (No langchain imports required — we'll format the prompt string
# and call the model's invoke() method directly.)

load_dotenv()
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")

# ---------- KNOWLEDGE CORPUS ----------
KNOWLEDGE_CORPUS = """
[SECTION: IDENTITY]
Stationary Name: Galaxy Books
Owner Name: Raju Karki
Owner Role: Store Owner
Owner Phone Number: 9857026270

[SECTION: LOCATION]
Google Maps Location: https://maps.app.goo.gl/KMvVSQkbwH6VMJaM6
Near Landmark: Kanti Secondary School

[SECTION: BUSINESS]
Galaxy Books is a stationery and books store.
The store sells stationery items, books, and basic school and office supplies.

[SECTION: PRODUCTS]
- Notebooks and registers
- Pens, pencils, erasers, sharpeners
- School bags and basic accessories
- Office stationery (files, paper, folders)
- Art and drawing materials
- General books and educational materials

[SECTION: SERVICES]
- Photocopying
- Printing (basic)
- Book ordering on request
- School stationery sets

[SECTION: CUSTOMERS]
- School students
- College students
- Teachers
- Local residents

[SECTION: RULES]
- Answer strictly from this knowledge corpus
- No guessing or inference
- If information is missing, respond exactly:
"Information not available."
"""

# ---------- SYSTEM / PROMPT ----------
SYSTEM_RULES = """
You are a stationary retrieval agent.

Rules:
- Use ONLY the Knowledge Corpus
- Identify relevant sections before answering
- Do NOT use outside knowledge
- If no section answers the question, reply exactly:
"Information not available in knowledge base."
"""

PROMPT_TEMPLATE = """
{rules}

Knowledge Corpus:
{knowledge}

User Question:
{question}

Answer:
"""


# ---------- LLM ----------
llm = ChatGoogleGenerativeAI(
    model="gemini-2.5-flash",
    google_api_key=GEMINI_API_KEY,
    temperature=0
)

def render_prompt(rules: str, knowledge: str, question: str) -> str:
    return PROMPT_TEMPLATE.format(rules=rules, knowledge=knowledge, question=question)

# ---------- API ----------
app = FastAPI()

class Query(BaseModel):
    query: str

@app.post("/query")
def query_llm(q: Query):
    prompt = render_prompt(SYSTEM_RULES, KNOWLEDGE_CORPUS, q.query)
    answer = llm.invoke(prompt)
    return {"answer": answer}

# ---------- CLI ----------
def cli(question: str):
    prompt = render_prompt(SYSTEM_RULES, KNOWLEDGE_CORPUS, question)
    answer = llm.invoke(prompt)
    print("\nAnswer:\n", answer)

if __name__ == "__main__":
    if len(sys.argv) > 1:
        cli(" ".join(sys.argv[1:]))
    else:
        import uvicorn
        uvicorn.run(app, host="0.0.0.0", port=8000)
