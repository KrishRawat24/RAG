import requests
import chromadb

# --- Config ---
TOGETHER_API_KEY = "2b003e14054525c640b34fa93d2a5e1f9f1932472ea389d389b8bb3886c3024f"  # 🔁 Replace with your real key

EMBEDDING_MODEL = "togethercomputer/m2-bert-80M-32k-retrieval"
CHAT_MODEL = "mistralai/Mixtral-8x7B-Instruct-v0.1"  # You can use LLaMA or other chat models too

# --- ChromaDB setup ---
chroma_client = chromadb.Client()
collection = chroma_client.get_or_create_collection("personal_memory")

# --- Embedder ---
def get_embedding(texts):
    url = "https://api.together.xyz/v1/embeddings"
    headers = {
        "Authorization": f"Bearer {TOGETHER_API_KEY}",
        "Content-Type": "application/json"
    }
    payload = {"model": EMBEDDING_MODEL, "input": texts}
    res = requests.post(url, headers=headers, json=payload)
    if res.status_code == 200:
        return [d["embedding"] for d in res.json()["data"]]
    else:
        raise Exception(f"Embedding error: {res.text}")\

# --- Ingest Personal Memory ---
personal_data = [
    "Krish is a software developer who loves Python and AI.",
    "He enjoys playing football on weekends.",
    "Krish has a pet dog named Bruno."
]
ids = [f"doc{i}" for i in range(len(personal_data))]
embeddings = get_embedding(personal_data)
collection.add(documents=personal_data, embeddings=embeddings, ids=ids)

# --- Retrieve Relevant Memory ---
def retrieve_memory(query):
    query_vec = get_embedding([query])
    results = collection.query(query_embeddings=query_vec, n_results=3)
    return "\n".join(results['documents'][0]) if results['documents'] else ""

# --- Decide if Memory Is Needed ---
def needs_memory(question):
    keywords = ["krish", "dog", "pet", "developer", "football", "python", "ai", "hobby"]
    return any(word in question.lower() for word in keywords)

# --- Together AI Chat Model Call ---
def ask_llm(messages):
    url = "https://api.together.xyz/v1/chat/completions"
    headers = {
        "Authorization": f"Bearer {TOGETHER_API_KEY}",
        "Content-Type": "application/json"
    }
    payload = {
        "model": CHAT_MODEL,
        "messages": messages,
        "temperature": 0.7
    }
    res = requests.post(url, headers=headers, json=payload)
    if res.status_code == 200:
        return res.json()["choices"][0]["message"]["content"]
    else:
        raise Exception(f"LLM error: {res.text}")

# --- Chat Function with Memory + History ---
chat_history = [
    {"role": "system", "content": "You are a helpful assistant. Only use personal memory if needed."}
]

def chat_with_bot(user_input):
    if needs_memory(user_input):
        memory = retrieve_memory(user_input)
        context = f"Personal memory (relevant):\n{memory}"
        chat_history.append({"role": "user", "content": context + "\n\nUser: " + user_input})
    else:
        chat_history.append({"role": "user", "content": user_input})

    reply = ask_llm(chat_history)
    chat_history.append({"role": "assistant", "content": reply})
    return reply

# --- Run Chatbot ---
print("🤖 Chatbot with conditional memory is running. Type 'exit' to quit.")
while True:
    user_input = input("You: ")
    if user_input.lower() == "exit":
        break
    try:
        response = chat_with_bot(user_input)
        print("Bot:", response)
    except Exception as e:
        print("Error:", e)
