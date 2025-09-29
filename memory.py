import os, json
from sentence_transformers import SentenceTransformer
import numpy as np
import faiss
from pathlib import Path
import time

DATA_DIR = Path('memory_store')
DATA_DIR.mkdir(exist_ok=True)

class MemoryManager:
    def __init__(self, namespace='default'):
        self.namespace = namespace
        self.short_dir = DATA_DIR / f"{namespace}_short"
        self.long_dir = DATA_DIR / f"{namespace}_long"
        self.short_dir.mkdir(exist_ok=True)
        self.long_dir.mkdir(exist_ok=True)

        # embedding model
        self.embed_model = SentenceTransformer('all-MiniLM-L6-v2')
        self.index_path = self.long_dir / 'faiss.index'
        self.meta_path = self.long_dir / 'meta.json'

        if self.index_path.exists() and self.meta_path.exists():
            try:
                self.index = faiss.read_index(str(self.index_path))
                with open(self.meta_path, 'r', encoding='utf-8') as f:
                    self.metadata = json.load(f)
            except Exception as e:
                # on error, start fresh
                print('Failed loading FAISS index, starting new. Error:', e)
                self.index = None
                self.metadata = []
        else:
            self.index = None
            self.metadata = []

    # short-term memory (rolling buffer)
    def _short_path(self, user_id):
        return self.short_dir / f"{user_id}.json"

    def add_short_term(self, user_id, role, text):
        p = self._short_path(user_id)
        if p.exists():
            data = json.loads(p.read_text(encoding='utf-8'))
        else:
            data = []
        data.append({'role': role, 'text': text, 'ts': int(time.time())})
        data = data[-40:]
        p.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding='utf-8')

    def get_short_term_context(self, user_id, n=6):
        p = self._short_path(user_id)
        if not p.exists():
            return []
        data = json.loads(p.read_text(encoding='utf-8'))
        out = []
        for item in data[-n:]:
            role = 'assistant' if item['role'] == 'assistant' else 'user'
            out.append((role, item['text']))
        return out

    def get_full_short_term(self, user_id):
        p = self._short_path(user_id)
        if not p.exists():
            return []
        return json.loads(p.read_text(encoding='utf-8'))

    # long-term memory with FAISS
    def embed_dim(self):
        vec = self.embed_model.encode('test', show_progress_bar=False)
        return len(vec)

    def _ensure_index(self):
        if self.index is None:
            d = self.embed_dim()
            self.index = faiss.IndexFlatL2(d)
            self.metadata = []

    def add_long_term(self, user_id, text):
        emb = self.embed_model.encode(text, show_progress_bar=False)
        emb = np.array([emb]).astype('float32')
        if self.index is None:
            self.index = faiss.IndexFlatL2(len(emb[0]))
            self.metadata = []
        self.index.add(emb)
        self.metadata.append({'user_id': user_id, 'text': text})
        # save
        faiss.write_index(self.index, str(self.index_path))
        with open(self.meta_path, 'w', encoding='utf-8') as f:
            json.dump(self.metadata, f, ensure_ascii=False, indent=2)

    def search_long_term(self, user_id, query, k=3):
        if self.index is None or len(self.metadata) == 0:
            return []
        qv = self.embed_model.encode(query, show_progress_bar=False).astype('float32')
        qv = qv.reshape(1, -1)
        D, I = self.index.search(qv, k)
        results = []
        for idx in I[0]:
            if idx < 0 or idx >= len(self.metadata):
                continue
            meta = self.metadata[idx]
            if meta.get('user_id') == user_id:
                results.append(meta)
        return results

    def get_all_long_term(self, user_id):
        return [m for m in self.metadata if m.get('user_id') == user_id]

