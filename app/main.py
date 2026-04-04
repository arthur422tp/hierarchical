import os
import pickle
from pathlib import Path
from time import perf_counter
from typing import Any

import numpy as np
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
from langchain_openai import ChatOpenAI
from pydantic import BaseModel

from app.config import (
    API_TITLE,
    APP_DIR,
    CHUNK_OVERLAP,
    CHUNK_SIZE,
    CORS_ORIGINS,
    DATA_DIR,
    MAX_CHUNKS,
    MAX_TOKENS,
    STATIC_DIR,
)
from hierarchical_rag import WordEmbedding, create_ahc_tree, extraction_tree_search, tree_search


load_dotenv()

app = FastAPI(title=API_TITLE)


def _create_chat_llm() -> ChatOpenAI:
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        raise ValueError("OPENAI_API_KEY is required for /query requests.")

    kwargs = {"api_key": api_key, "max_tokens": MAX_TOKENS}
    if os.getenv("OPENAI_MODEL"):
        kwargs["model"] = os.getenv("OPENAI_MODEL")
    if os.getenv("OPENAI_TEMPERATURE"):
        try:
            kwargs["temperature"] = float(os.getenv("OPENAI_TEMPERATURE"))
        except ValueError:
            pass
    if os.getenv("OPENAI_TOP_P"):
        try:
            kwargs["top_p"] = float(os.getenv("OPENAI_TOP_P"))
        except ValueError:
            pass
    return ChatOpenAI(**kwargs)


class AppState:
    def __init__(self) -> None:
        self.model = None
        self.trees: dict[str, Any] = {}
        self.llm = None


app.state.app_state = AppState()

app.add_middleware(
    CORSMiddleware,
    allow_origins=CORS_ORIGINS,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")


class QueryRequest(BaseModel):
    query: str
    use_extraction: bool = False
    text_name: str
    prompt_type: str = "task_oriented"


class QueryResponse(BaseModel):
    answer: str
    retrieved_docs: list[str]


class TextListResponse(BaseModel):
    available_texts: list[str]


class GeneratedFunction:
    @staticmethod
    def _invoke(llm, prompt: str) -> str:
        response = llm.invoke(prompt)
        return getattr(response, "content", str(response))

    @classmethod
    def task_oriented(cls, query: str, llm, retrieved_docs: list[str]) -> str:
        context = "\n\n".join(retrieved_docs)
        prompt = (
            "Use the retrieved context to answer the user query.\n\n"
            f"Query:\n{query}\n\n"
            f"Context:\n{context}"
        )
        return cls._invoke(llm, prompt)

    @classmethod
    def rag_cot(cls, query: str, llm, retrieved_docs: list[str]) -> str:
        context = "\n\n".join(retrieved_docs)
        prompt = (
            "Answer the query step by step using only the retrieved context.\n\n"
            f"Query:\n{query}\n\n"
            f"Context:\n{context}"
        )
        return cls._invoke(llm, prompt)


@app.on_event("startup")
async def startup_event():
    try:
        model_loader = WordEmbedding()
        app.state.app_state.model = model_loader.load_model()
    except Exception as exc:  # pragma: no cover
        print(f"Failed to load embedding model: {exc}")

    if os.getenv("OPENAI_API_KEY"):
        try:
            app.state.app_state.llm = _create_chat_llm()
        except Exception as exc:  # pragma: no cover
            print(f"Failed to initialize OpenAI client: {exc}")


def _load_llm():
    if app.state.app_state.llm is not None:
        return app.state.app_state.llm
    app.state.app_state.llm = _create_chat_llm()
    return app.state.app_state.llm


def _load_model():
    if app.state.app_state.model is not None:
        return app.state.app_state.model

    model_loader = WordEmbedding()
    app.state.app_state.model = model_loader.load_model()
    return app.state.app_state.model


def _tree_paths(text_name: str) -> tuple[Path, Path]:
    embeddings_path = DATA_DIR / f"{text_name}_embeddings.pkl"
    texts_path = DATA_DIR / f"{text_name}.pkl"
    return embeddings_path, texts_path


def get_tree(text_name: str):
    if text_name in app.state.app_state.trees:
        return app.state.app_state.trees[text_name]

    embeddings_path, texts_path = _tree_paths(text_name)
    if not embeddings_path.exists():
        raise FileNotFoundError(f"Missing embeddings file: {embeddings_path}")
    if not texts_path.exists():
        raise FileNotFoundError(f"Missing text file: {texts_path}")

    with embeddings_path.open("rb") as embeddings_file:
        vectors = pickle.load(embeddings_file)
    with texts_path.open("rb") as texts_file:
        texts = pickle.load(texts_file)

    if not isinstance(vectors, np.ndarray):
        vectors = np.array(vectors)

    tree = create_ahc_tree(vectors, texts)
    app.state.app_state.trees[text_name] = tree
    return tree


def get_available_texts() -> list[str]:
    if not DATA_DIR.exists():
        return []

    files = list(DATA_DIR.iterdir())
    texts = {file.stem for file in files if file.suffix == ".pkl" and not file.name.endswith("_embeddings.pkl")}
    embeddings = {
        file.name.removesuffix("_embeddings.pkl")
        for file in files
        if file.name.endswith("_embeddings.pkl")
    }
    return sorted(texts & embeddings)


@app.get("/", response_class=HTMLResponse)
async def read_root():
    index_path = STATIC_DIR / "index.html"
    try:
        return index_path.read_text(encoding="utf-8")
    except FileNotFoundError as exc:
        raise HTTPException(status_code=500, detail="Static UI file not found.") from exc


@app.get("/available-texts", response_model=TextListResponse)
async def get_texts():
    return TextListResponse(available_texts=get_available_texts())


@app.post("/query", response_model=QueryResponse)
async def process_query(request: QueryRequest):
    if not request.query.strip():
        raise HTTPException(status_code=400, detail="Query must not be empty.")

    try:
        model = _load_model()
        llm = _load_llm()
        tree = get_tree(request.text_name)
    except (FileNotFoundError, ValueError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    start = perf_counter()
    if request.use_extraction:
        retrieved_docs = extraction_tree_search(
            tree,
            request.query,
            model,
            CHUNK_SIZE,
            CHUNK_OVERLAP,
            llm,
            MAX_CHUNKS,
        )
    else:
        retrieved_docs = tree_search(
            tree,
            request.query,
            model,
            CHUNK_SIZE,
            CHUNK_OVERLAP,
            MAX_CHUNKS,
        )

    if request.prompt_type == "cot":
        answer = GeneratedFunction.rag_cot(request.query, llm, retrieved_docs)
    else:
        answer = GeneratedFunction.task_oriented(request.query, llm, retrieved_docs)

    duration = perf_counter() - start
    print(f"/query completed in {duration:.2f}s")

    return QueryResponse(answer=answer, retrieved_docs=retrieved_docs)


if __name__ == "__main__":
    os.makedirs(APP_DIR, exist_ok=True)
    os.makedirs(STATIC_DIR, exist_ok=True)

    import uvicorn

    uvicorn.run("app.main:app", host="0.0.0.0", port=8000, reload=True)
