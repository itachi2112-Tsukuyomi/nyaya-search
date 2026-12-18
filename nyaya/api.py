"""Search API.

    uvicorn nyaya.api:app --port 8080
"""

from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException, Query
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import FileResponse

from .search import Searcher

searcher: Searcher | None = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    global searcher
    searcher = Searcher()
    searcher.vectors.search("warm up")  # load the embedding model before the first request
    yield


app = FastAPI(title="Nyaya Search", lifespan=lifespan)


@app.get("/", include_in_schema=False)
def index():
    return FileResponse(Path(__file__).parent / "static" / "index.html")


@app.get("/search")
async def search(q: str = Query(min_length=2, max_length=500),
                 mode: str = Query("hybrid", pattern="^(bm25|vector|hybrid)$"),
                 k: int = Query(10, ge=1, le=50)):
    # Searching is CPU-bound (NumPy + the embedding model): keep it off the event loop.
    result = await run_in_threadpool(searcher.search, q, mode, k)
    meta = await run_in_threadpool(searcher.details, [d for d, _ in result.ids])
    return {
        "query": q, "mode": mode, "took_ms": round(result.took_ms, 1),
        "results": [{**meta.get(d, {"id": d}), "score": round(s, 4)} for d, s in result.ids],
    }


@app.get("/judgments/{judgment_id}")
def judgment(judgment_id: str):
    found = searcher.details([judgment_id])
    if not found:
        raise HTTPException(404, "judgment not found")
    return found[judgment_id]
