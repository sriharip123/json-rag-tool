import asyncio
import json
import pathlib
import time
from collections import deque
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from langchain_core.callbacks import BaseCallbackHandler

app = FastAPI(title="JSON ↔ Text RAG API", version="1.0")

_llm = None
_vectorstore = None
_retriever = None
_text_to_json_chain = None
_json_to_text_chain = None
_initialized = False
_last_error = "Not started"
_prompt_history = deque(maxlen=5)  # Store last 5 prompts

FAISS_INDEX_PATH = "/app/faiss_index"
PROMPT_HISTORY_FILE = "/app/prompt_history.json"

# Load prompt history from file on startup
def load_prompt_history():
    global _prompt_history
    try:
        if pathlib.Path(PROMPT_HISTORY_FILE).exists():
            with open(PROMPT_HISTORY_FILE, 'r') as f:
                data = json.load(f)
                _prompt_history = deque(data, maxlen=5)
                print(f"Loaded {len(_prompt_history)} prompts from history file")
    except Exception as e:
        print(f"Failed to load prompt history: {e}")

# Save prompt history to file
def save_prompt_history():
    try:
        with open(PROMPT_HISTORY_FILE, 'w') as f:
            json.dump(list(_prompt_history), f, indent=2)
    except Exception as e:
        print(f"Failed to save prompt history: {e}")

# Callback handler to capture prompts
class PromptCaptureHandler(BaseCallbackHandler):
    def __init__(self):
        self.captured_prompt = None
    
    def on_chat_model_start(self, serialized, messages, **kwargs):
        # Capture the messages sent to the chat model
        self.captured_prompt = [{"role": msg.type, "content": msg.content} for msg in messages[0]]

async def init_deps():
    global _llm, _vectorstore, _retriever, _text_to_json_chain, _json_to_text_chain, _initialized, _last_error
    if _initialized:
        return

    print("Initializing Ollama + FAISS + RAG chains...")
    for i in range(30):
        try:
            from langchain_ollama import OllamaEmbeddings, ChatOllama
            from langchain_community.vectorstores.faiss import FAISS
            from langchain_core.prompts import ChatPromptTemplate
            from langchain_core.output_parsers import JsonOutputParser, StrOutputParser

            embeddings = OllamaEmbeddings(model="llama3.1:8b", base_url="http://ollama:11434")
            llm = ChatOllama(model="llama3.1:8b", temperature=0.0, base_url="http://ollama:11434")
            await asyncio.to_thread(llm.invoke, "ping")
            print("Ollama connected")

            # Graceful FAISS load with file check + fallback
            vectorstore = None
            index_path = pathlib.Path(FAISS_INDEX_PATH)
            if index_path.exists() and (index_path / "index.faiss").exists():  # FIXED: Check for index.faiss specifically
                try:
                    vectorstore = await asyncio.to_thread(
                        FAISS.load_local,
                        FAISS_INDEX_PATH,
                        embeddings,
                        allow_dangerous_deserialization=True
                    )
                    print(f"Loaded FAISS index with {vectorstore.index.ntotal} vectors")
                except Exception as load_err:
                    print(f"Failed to load FAISS index: {load_err}. Starting fresh.")
                    vectorstore = None

            # Fallback: Create new if load failed or missing
            if vectorstore is None:
                vectorstore = await asyncio.to_thread(
                    FAISS.from_texts,
                    ["placeholder"],  # Initial empty
                    embeddings
                )
                print("Created new FAISS index")

            retriever = vectorstore.as_retriever(search_kwargs={"k": 2})

            # Text → JSON chain
            _text_to_json_chain = (
                {"context": retriever | (lambda docs: "\n\n".join(d.page_content for d in docs) if docs else ""),
                 "input": lambda x: x}
                | ChatPromptTemplate.from_messages([
                    ("system", "Output ONLY valid JSON. Use retrieved examples as reference. No explanations.\n\nExamples:\n{context}"),
                    ("human", "{input}")
                ])
                | llm
                | JsonOutputParser()
            )

            # JSON → Text chain
            _json_to_text_chain = (
                {"context": retriever | (lambda docs: "\n\n".join(d.page_content for d in docs) if docs else ""),
                 "input": lambda x: json.dumps(x, indent=2)}
                | ChatPromptTemplate.from_messages([
                    ("system", "Describe the JSON in clear English using retrieved examples for style.\n\nExamples:\n{context}"),
                    ("human", "Describe this JSON:\n{input}")
                ])
                | llm
                | StrOutputParser()
            )

            _llm, _vectorstore, _retriever = llm, vectorstore, retriever
            _initialized = True
            print("RAG API 100% READY — FAISS LOCAL MODE")
            return

        except Exception as e:
            _last_error = str(e)
            print(f"Retry {i+1}/30: {e}")
            await asyncio.sleep(2)

    _last_error = "Failed to initialize after 30 attempts"
    print(_last_error)

@app.on_event("startup")
async def startup():
    load_prompt_history()
    asyncio.create_task(init_deps())

@app.get("/health")
def health():
    return {"status": "ready" if _initialized else "initializing...", "last_error": _last_error if not _initialized else None}

@app.post("/ingest-paired")
async def ingest_paired():
    if not _initialized:
        raise HTTPException(503, "Still initializing...")
    
    start_time = time.time()
    print(f"[{time.strftime('%H:%M:%S')}] Starting ingest-paired...")
    
    path = pathlib.Path("/app/context_examples.json")
    if not path.exists():
        print(f"ERROR: File not found at {path}")
        raise HTTPException(400, "Missing context_examples.json")
    
    read_start = time.time()
    print(f"[{time.strftime('%H:%M:%S')}] Reading file from {path}")
    data = json.loads(path.read_text())
    read_time = time.time() - read_start
    print(f"[{time.strftime('%H:%M:%S')}] Loaded {len(data)} examples from JSON file (took {read_time:.2f}s)")
    
    format_start = time.time()
    docs = [f"JSON:\n{json.dumps(d['json'], indent=2)}\n\nTEXT:\n{d['text']}" for d in data]
    format_time = time.time() - format_start
    print(f"[{time.strftime('%H:%M:%S')}] Formatted {len(docs)} documents for ingestion (took {format_time:.2f}s)")
    
    embed_start = time.time()
    print(f"[{time.strftime('%H:%M:%S')}] Adding texts to vectorstore (generating embeddings)...")
    await asyncio.to_thread(_vectorstore.add_texts, docs)
    embed_time = time.time() - embed_start
    print(f"[{time.strftime('%H:%M:%S')}] Texts added successfully (took {embed_time:.2f}s)")
    
    save_start = time.time()
    print(f"[{time.strftime('%H:%M:%S')}] Saving FAISS index to disk...")
    await asyncio.to_thread(_vectorstore.save_local, FAISS_INDEX_PATH)
    save_time = time.time() - save_start
    print(f"[{time.strftime('%H:%M:%S')}] FAISS index saved (took {save_time:.2f}s)")
    
    total_time = time.time() - start_time
    print(f"[{time.strftime('%H:%M:%S')}] ✓ Ingested {len(docs)} paired examples - TOTAL TIME: {total_time:.2f}s")
    
    return {"ingested": len(docs)}

class TextInput(BaseModel):
    text: str

class JsonInput(BaseModel):
    json_str: str

@app.post("/text-to-json")
async def text_to_json(payload: TextInput):
    if not _initialized:
        raise HTTPException(503, "Initializing")
    
    # Create callback handler to capture prompt
    callback = PromptCaptureHandler()
    
    # Get result with callback
    result = await asyncio.to_thread(
        _text_to_json_chain.invoke, 
        payload.text,
        {"callbacks": [callback]}
    )
    
    # Store in history
    prompt_entry = {
        "timestamp": time.strftime('%Y-%m-%d %H:%M:%S'),
        "endpoint": "text-to-json",
        "input": payload.text,
        "prompt": callback.captured_prompt,
        "output": result
    }
    _prompt_history.append(prompt_entry)
    save_prompt_history()
    
    return {"json": result}

@app.post("/json-to-text")
async def json_to_text(payload: JsonInput):
    if not _initialized:
        raise HTTPException(503, "Initializing")
    
    obj = json.loads(payload.json_str)
    
    # Create callback handler to capture prompt
    callback = PromptCaptureHandler()
    
    # Get result with callback
    result = await asyncio.to_thread(
        _json_to_text_chain.invoke,
        obj,
        {"callbacks": [callback]}
    )
    
    # Store in history
    prompt_entry = {
        "timestamp": time.strftime('%Y-%m-%d %H:%M:%S'),
        "endpoint": "json-to-text",
        "input": payload.json_str,
        "prompt": callback.captured_prompt,
        "output": result
    }
    _prompt_history.append(prompt_entry)
    save_prompt_history()
    
    return {"description": result}

@app.get("/prompt-history")
def get_prompt_history():
    """Get the last 5 prompts sent to the model"""
    return {"history": list(_prompt_history)}