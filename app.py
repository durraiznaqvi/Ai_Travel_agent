

from flask import Flask, render_template, request, Response, jsonify
from huggingface_hub import InferenceClient
import json
import time
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

app = Flask(__name__)

# ✅ Initialize Hugging Face Inference Client
client = InferenceClient(
    token=os.getenv("HF_API_KEY")  # load from .env instead of hardcoding
)

# ✅ Primary + Fallback Models
PRIMARY_MODEL = "mistralai/Mixtral-8x7B-Instruct-v0.1"
FALLBACK_MODEL = "meta-llama/Meta-Llama-3-8B-Instruct"

# ✅ Simple in-memory storage for chat history
memory_store = {}

def get_user_history(user_id="local_user"):
    return memory_store.get(user_id, [])

def update_user_history(user_id, role, content):
    if user_id not in memory_store:
        memory_store[user_id] = []
    memory_store[user_id].append({"role": role, "content": content})


# ✅ Safe call with retries and fallback
def safe_chat_completion(messages, retries=3, delay=5):
    models_to_try = [PRIMARY_MODEL, FALLBACK_MODEL]

    for model in models_to_try:
        for attempt in range(retries):
            try:
                return client.chat_completion(
                    model=model,
                    messages=messages,
                    max_tokens=1200,
                    temperature=0.7,
                    stream=True
                )
            except Exception as e:
                if attempt < retries - 1:
                    print(f"⚠️ Error with {model}: {e}. Retrying in {delay}s...")
                    time.sleep(delay)
                else:
                    print(f"❌ Failed with {model} after {retries} attempts.")
        print(f"👉 Switching to fallback model: {FALLBACK_MODEL}")

    raise Exception("All models failed after retries.")


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/chat/stream", methods=["POST"])
def chat_stream():
    data = request.get_json()
    user_message = data.get("message", "")
    user_id = data.get("user_id", "local_user")

    # ✅ Update memory with user message
    update_user_history(user_id, "user", user_message)

    # ✅ Prepare conversation messages
    history = get_user_history(user_id)
    system_message = {
        "role": "system",
        "content": "You are a helpful travel assistant. Keep answers relevant to the user query."
    }
    messages = [system_message] + history

    def generate():
        try:
            output = safe_chat_completion(messages)

            assistant_reply = ""
            for chunk in output:
                if hasattr(chunk, "choices") and chunk.choices:
                    delta = chunk.choices[0].delta.get("content", "")
                    if delta:
                        assistant_reply += delta
                        yield f"data: {json.dumps({'reply': delta})}\n\n"

            # ✅ Save full assistant reply into memory
            update_user_history(user_id, "assistant", assistant_reply)

        except Exception as e:
            error_msg = f"❌ Error in chat_stream: {str(e)}"
            print(error_msg)
            yield f"data: {json.dumps({'error': error_msg})}\n\n"

    return Response(generate(), mimetype="text/event-stream")


if __name__ == "__main__":
    app.run(debug=True)
