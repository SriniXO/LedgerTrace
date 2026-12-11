"""Load a chunk file and its cached bge-m3 vectors into Qdrant.

Needs: Qdrant running (`docker compose up -d qdrant` from the repo root), the chunk file
(`python -m scripts.chunk_docs`) and its vectors (`python -m scripts.embed_chunks`).

Usage (from backend/):  python -m scripts.build_index [--chunks fixed_800_100] [--recreate]
"""

import argparse
import sys
import time

from app.dataset import read_jsonl
from app.retrieval.embed import EmbeddingCache
from app.retrieval.index import DENSE, collection_name, create_collection, get_client, index_chunks
from scripts.chunk_docs import CHUNKS_DIR


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--chunks", default="fixed_800_100", help="chunk file name without .jsonl")
    parser.add_argument("--recreate", action="store_true", help="drop and rebuild the collection")
    args = parser.parse_args()

    path = CHUNKS_DIR / f"{args.chunks}.jsonl"
    if not path.exists():
        print(f"{path} missing; run `python -m scripts.chunk_docs` first", file=sys.stderr)
        return 1
    chunks = read_jsonl(path)
    client = get_client()
    try:
        client.get_collections()
    except Exception as e:  # noqa: BLE001 - any connection failure
        print(f"cannot reach Qdrant ({e}); run `docker compose up -d qdrant` from the repo root", file=sys.stderr)
        return 1

    name = collection_name(args.chunks)
    create_collection(client, name, recreate=args.recreate)
    start = time.time()

    def progress(done, total):
        if done % 2560 < 256 or done == total:
            print(f"  {done}/{total} upserted", flush=True)

    index_chunks(client, name, chunks, EmbeddingCache(), progress=progress)

    count = client.count(name, exact=True).count
    info = client.get_collection(name)
    print(f"collection {name}: {count} points (expected {len(chunks)}), status {info.status}, "
          f"vector '{DENSE}' {info.config.params.vectors[DENSE].size}-dim {info.config.params.vectors[DENSE].distance}, "
          f"{time.time() - start:.0f}s")
    return 0 if count == len(chunks) else 1


if __name__ == "__main__":
    sys.exit(main())
