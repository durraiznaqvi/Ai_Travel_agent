# Travel Assistant (Hugging Face Inference API + Long-Term Memory)
A ready-to-run Flask web app Travel Assistant using Hugging Face Inference API for LLM,
and Sentence-Transformers + FAISS for long-term semantic memory.

## Requirements
- Python 3.10+
- pip packages listed in requirements.txt
- HF API key (set as HF_API_KEY in .env)

## Quick start
1. Create and activate a virtual environment:
   ```bash
   python -m venv venv
   source venv/bin/activate   # mac/linux
   venv\Scripts\activate.bat  # windows
   ```
2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
3. Create a `.env` file with:
   ```
   HF_API_KEY=hf_XXXXXXXXXXXXXXXXXXXXXXXX
   HF_MODEL=HuggingFaceH4/zephyr-7b-beta
   ```
4. Run the app:
   ```bash
   python app.py
   ```
5. Open browser at http://127.0.0.1:5000

## Notes
- Long-term memory is stored under `memory_store/` as a FAISS index + metadata.
- If `faiss-cpu` is difficult to install, replace it with the SQLite fallback in `memory_sqlite.py` (not included).
