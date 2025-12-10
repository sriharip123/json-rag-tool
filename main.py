import asyncio
import json
import pathlib
import time
import hashlib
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
_document_hashes = set()  # Store hashes of ingested documents

FAISS_INDEX_PATH = "/app/faiss_index"
PROMPT_HISTORY_FILE = "/app/prompt_history.json"
DOCUMENT_HASHES_FILE = "/app/document_hashes.json"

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

# Load document hashes from file on startup
def load_document_hashes():
    global _document_hashes
    try:
        if pathlib.Path(DOCUMENT_HASHES_FILE).exists():
            with open(DOCUMENT_HASHES_FILE, 'r') as f:
                data = json.load(f)
                _document_hashes = set(data)
                print(f"Loaded {len(_document_hashes)} document hashes")
    except Exception as e:
        print(f"Failed to load document hashes: {e}")

# Save document hashes to file
def save_document_hashes():
    try:
        with open(DOCUMENT_HASHES_FILE, 'w') as f:
            json.dump(list(_document_hashes), f, indent=2)
    except Exception as e:
        print(f"Failed to save document hashes: {e}")

# Generate hash for a JSON/text pair
def get_document_hash(json_obj: dict, text: str) -> str:
    """Generate a unique hash for a JSON/text pair"""
    content = json.dumps(json_obj, sort_keys=True) + text
    return hashlib.sha256(content.encode()).hexdigest()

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
                {"context": (lambda x: json.dumps(x)) | retriever | (lambda docs: "\n\n".join(d.page_content for d in docs) if docs else ""),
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
    load_document_hashes()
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
    
    # Track hashes
    for d in data:
        doc_hash = get_document_hash(d['json'], d['text'])
        _document_hashes.add(doc_hash)
    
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
    
    # Save document hashes
    save_document_hashes()
    
    total_time = time.time() - start_time
    print(f"[{time.strftime('%H:%M:%S')}] ✓ Ingested {len(docs)} paired examples - TOTAL TIME: {total_time:.2f}s")
    
    return {"ingested": len(docs)}

class TextInput(BaseModel):
    text: str

class JsonInput(BaseModel):
    json_str: str

class PairedExample(BaseModel):
    json: dict
    text: str

@app.post("/ingest-example")
async def ingest_example(payload: PairedExample):
    """Add a single JSON/text pair to the vector store"""
    if not _initialized:
        raise HTTPException(503, "Still initializing...")
    
    start_time = time.time()
    print(f"[{time.strftime('%H:%M:%S')}] Starting ingest-example...")
    
    # Check for duplicate
    doc_hash = get_document_hash(payload.json, payload.text)
    if doc_hash in _document_hashes:
        print(f"[{time.strftime('%H:%M:%S')}] Duplicate detected, skipping ingestion")
        return {
            "success": False,
            "message": "Duplicate entry detected - this example already exists in the vector store",
            "hash": doc_hash
        }
    
    # Format for vector store
    doc = f"JSON:\n{json.dumps(payload.json, indent=2)}\n\nTEXT:\n{payload.text}"
    
    # Add to vector store
    embed_start = time.time()
    print(f"[{time.strftime('%H:%M:%S')}] Adding to vectorstore (generating embedding)...")
    await asyncio.to_thread(_vectorstore.add_texts, [doc])
    embed_time = time.time() - embed_start
    print(f"[{time.strftime('%H:%M:%S')}] Text added successfully (took {embed_time:.2f}s)")
    
    # Track hash
    _document_hashes.add(doc_hash)
    
    # Save FAISS index
    save_start = time.time()
    print(f"[{time.strftime('%H:%M:%S')}] Saving FAISS index to disk...")
    await asyncio.to_thread(_vectorstore.save_local, FAISS_INDEX_PATH)
    save_time = time.time() - save_start
    print(f"[{time.strftime('%H:%M:%S')}] FAISS index saved (took {save_time:.2f}s)")
    
    # Save document hashes
    save_document_hashes()
    
    total_time = time.time() - start_time
    print(f"[{time.strftime('%H:%M:%S')}] ✓ Example ingested - TOTAL TIME: {total_time:.2f}s")
    
    return {
        "success": True,
        "message": "Example added to vector store",
        "ingestion_time": f"{total_time:.2f}s",
        "hash": doc_hash
    }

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
    
    try:
        obj = json.loads(payload.json_str)
    except json.JSONDecodeError as e:
        raise HTTPException(400, f"Invalid JSON: {str(e)}")
    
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

@app.get("/document-hashes")
def get_document_hashes():
    """Get all document hashes currently tracked"""
    return {
        "total_hashes": len(_document_hashes),
        "hashes": list(_document_hashes)
    }

@app.post("/verify-and-cleanup-duplicates")
async def verify_and_cleanup_duplicates():
    """Verify FAISS index for duplicates and rebuild without them"""
    global _vectorstore, _retriever
    if not _initialized:
        raise HTTPException(503, "Still initializing...")
    
    print(f"[{time.strftime('%H:%M:%S')}] Starting duplicate verification from FAISS index...")
    
    # Get all documents from FAISS docstore
    docstore = _vectorstore.docstore
    all_docs = list(docstore._dict.values())
    
    print(f"[{time.strftime('%H:%M:%S')}] Found {len(all_docs)} documents in FAISS index")
    
    # Parse documents and calculate hashes
    doc_hashes = {}
    duplicates = []
    unique_docs = []
    
    for idx, doc in enumerate(all_docs):
        content = doc.page_content
        
        # Try to parse JSON and TEXT from the document
        try:
            if "JSON:" in content and "TEXT:" in content:
                json_part = content.split("TEXT:")[0].replace("JSON:", "").strip()
                text_part = content.split("TEXT:")[1].strip()
                
                # Parse JSON
                json_obj = json.loads(json_part)
                doc_hash = get_document_hash(json_obj, text_part)
                
                if doc_hash in doc_hashes:
                    duplicates.append({
                        "index": idx,
                        "duplicate_of_index": doc_hashes[doc_hash],
                        "hash": doc_hash,
                        "text_preview": text_part[:100] + "..." if len(text_part) > 100 else text_part
                    })
                else:
                    doc_hashes[doc_hash] = idx
                    unique_docs.append(content)
            else:
                # Keep non-standard format docs
                unique_docs.append(content)
        except Exception as e:
            print(f"[{time.strftime('%H:%M:%S')}] Warning: Could not parse document {idx}: {e}")
            unique_docs.append(content)
    
    # If duplicates found, rebuild FAISS index
    if duplicates:
        print(f"[{time.strftime('%H:%M:%S')}] Rebuilding FAISS index with {len(unique_docs)} unique documents...")
        
        from langchain_ollama import OllamaEmbeddings
        from langchain_community.vectorstores.faiss import FAISS
        
        embeddings = OllamaEmbeddings(model="llama3.1:8b", base_url="http://ollama:11434")
        
        # Create new FAISS index with unique documents
        new_vectorstore = await asyncio.to_thread(
            FAISS.from_texts,
            unique_docs,
            embeddings
        )
        
        # Save new index
        await asyncio.to_thread(new_vectorstore.save_local, FAISS_INDEX_PATH)
        
        # Update global vectorstore and retriever
        _vectorstore = new_vectorstore
        _retriever = _vectorstore.as_retriever(search_kwargs={"k": 2})
        
        print(f"[{time.strftime('%H:%M:%S')}] FAISS index rebuilt successfully")
    
    # Update hash store
    _document_hashes.clear()
    _document_hashes.update(doc_hashes.keys())
    save_document_hashes()
    
    print(f"[{time.strftime('%H:%M:%S')}] Verification complete: {len(duplicates)} duplicates removed")
    
    return {
        "success": True,
        "total_documents": len(all_docs),
        "unique_documents": len(unique_docs),
        "duplicates_found": len(duplicates),
        "duplicates_removed": len(duplicates),
        "duplicates": duplicates,
        "message": f"FAISS index {'rebuilt with' if duplicates else 'verified,'} {len(unique_docs)} unique documents"
    }