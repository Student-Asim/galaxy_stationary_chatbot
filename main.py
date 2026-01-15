import os
import sys
import time
import threading
import requests
from fastapi import FastAPI, Query
from fastapi.responses import PlainTextResponse
from pydantic import BaseModel
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langchain_google_genai import ChatGoogleGenerativeAI

load_dotenv()

OPENROUTER_API_KEY = os.getenv("OPENROUTER_API_KEY")
PAGE_ACCESS_TOKEN = os.getenv("PAGE_ACCESS_TOKEN")
VERIFY_TOKEN = os.getenv("VERIFY_TOKEN")

# ---------- KNOWLEDGE CORPUS ----------
KNOWLEDGE_CORPUS = """
[ID]
Name: Galaxy Books
Owner: Raju Karki
Phone: 9857026270

[LOC]
Map: https://maps.app.goo.gl/KMvVSQkbwH6VMJaM6
Address: Rupendehi, Butwal-4, Jesischock
Near: Kanti Secondary School

[BIZ]
Stationery and books store.
Sells school and office supplies.

[PROD]
Notebooks, pens, pencils
School bags
Office files, paper
Art materials
Books

[SERV]
Photocopy
Basic printing
Book orders
School sets
"""

SYSTEM_RULES = """
When user queries with a greeting, respond like "Hello! How can I assist you today?"
Answer questions using ONLY the DATA provided above.
After finishing the answer, optionally prompt the user about anything related to their query.
If information is missing, reply exactly:
Information not available.
"""

PROMPT_TEMPLATE = """{rules}

DATA:
{knowledge}

Q: {question}
A:"""

# ---------- LLM ----------
# llm = ChatGoogleGenerativeAI(
#     model="gemini-2.5-flash",
#     google_api_key=GEMINI_API_KEY,
#     temperature=0,
#     max_output_tokens=300
# )
llm = ChatOpenAI(
    model="google/gemini-2.5-flash",
    api_key=OPENROUTER_API_KEY,
    base_url="https://openrouter.ai/api/v1",
    temperature=0,
    max_tokens=300,
)


def ask_llm(question: str) -> str:
    prompt = PROMPT_TEMPLATE.format(
        rules=SYSTEM_RULES.strip(),
        knowledge=KNOWLEDGE_CORPUS.strip(),
        question=question.strip()
    )
    return llm.invoke(prompt).content.strip()

# ---------- Messenger typing simulation ----------
def simulate_typing(recipient_id: str, duration: float = 2.5):
    """
    Sends typing indicator repeatedly for 'duration' seconds
    """
    interval = 1.0  # send every 1 second
    start_time = time.time()
    while time.time() - start_time < duration:
        url = "https://graph.facebook.com/v17.0/me/messages"
        params = {"access_token": PAGE_ACCESS_TOKEN}
        payload = {"recipient": {"id": recipient_id}, "sender_action": "typing_on"}
        requests.post(url, params=params, json=payload)
        time.sleep(interval)

# ---------- Messenger Send ----------
def send_message(recipient_id: str, text: str):
    url = "https://graph.facebook.com/v17.0/me/messages"
    params = {"access_token": PAGE_ACCESS_TOKEN}
    payload = {"recipient": {"id": recipient_id}, "message": {"text": text}}
    requests.post(url, params=params, json=payload)

# ---------- FASTAPI ----------
app = FastAPI()

# --- Webhook verification ---
@app.get("/webhook")
def verify(
    hub_mode: str = Query(None, alias="hub.mode"),
    hub_verify_token: str = Query(None, alias="hub.verify_token"),
    hub_challenge: str = Query(None, alias="hub.challenge"),
):
    if hub_mode == "subscribe" and hub_verify_token == VERIFY_TOKEN:
        return PlainTextResponse(hub_challenge)
    return PlainTextResponse("verification_failed", status_code=403)

# --- Incoming messages ---
@app.post("/webhook")
async def webhook(payload: dict):
    for entry in payload.get("entry", []):
        for event in entry.get("messaging", []):
            sender_id = event.get("sender", {}).get("id")

            if "message" in event and "text" in event["message"]:
                user_text = event["message"]["text"]

                # Print incoming message
                print(f"[Messenger] From {sender_id}: {user_text}")

                # Start typing indicator in a separate thread
                typing_thread = threading.Thread(target=simulate_typing, args=(sender_id, 2.5))
                typing_thread.start()

                # Get LLM response (blocks here)
                reply = ask_llm(user_text)

                # Wait for typing thread to finish
                typing_thread.join()

                # Print reply
                print(f"[Reply] To {sender_id}: {reply}")

                # Send reply to Messenger
                send_message(sender_id, reply)

    return {"status": "ok"}

# ---------- CLI ----------
if __name__ == "__main__":
    if len(sys.argv) > 1:
        print(ask_llm(" ".join(sys.argv[1:])))
    else:
        import uvicorn
        uvicorn.run(app, host="0.0.0.0", port=8000)
