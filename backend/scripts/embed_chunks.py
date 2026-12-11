"""Check, verify or fill the bge-m3 embedding cache for a chunk file.

Fast path (free GPU): run backend/notebooks/embed_chunks_colab.ipynb on Colab or Kaggle and copy
the shard it produces into data/processed/embeddings/BAAI__bge-m3/. Then check and verify here.

Usage (from backend/):
  python -m scripts.embed_chunks                  # report how many chunks are cached / missing
  python -m scripts.embed_chunks --verify 5       # re-embed 5 cached chunks on CPU, compare vectors
  python -m scripts.embed_chunks --embed          # embed missing chunks on CPU (slow: ~0.6 chunk/s)
Options: --chunks fixed_800_100 (file in data/processed/chunks/)
"""

import argparse
import random
import sys
import time

import numpy as np

from app.dataset import read_jsonl
from app.retrieval.embed import DIM, EmbeddingCache, embed_texts, load_model, normalize
from scripts.chunk_docs import CHUNKS_DIR


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--chunks", default="fixed_800_100", help="chunk file name without .jsonl")
    parser.add_argument("--embed", action="store_true", help="embed missing chunks with the local CPU model")
    parser.add_argument("--verify", type=int, default=0, metavar="N", help="re-embed N cached chunks and compare")
    args = parser.parse_args()

    path = CHUNKS_DIR / f"{args.chunks}.jsonl"
    if not path.exists():
        print(f"{path} missing; run `python -m scripts.chunk_docs` first", file=sys.stderr)
        return 1
    texts = [c["text"] for c in read_jsonl(path)]
    cache = EmbeddingCache()
    missing = [t for t in texts if not cache.has(t)]
    print(f"{args.chunks}: {len(texts)} chunks, {len(texts) - len(missing)} cached, {len(missing)} missing "
          f"(cache: {cache.dir}, {len(cache)} vectors)")

    if args.embed and missing:
        start = time.time()

        def progress(done, total):
            rate = done / (time.time() - start)
            print(f"  {done}/{total} embedded, {rate:.2f}/s, ~{(total - done) / rate / 60:.0f} min left", flush=True)

        embed_texts(missing, cache, progress=progress)
        print(f"embedded {len(missing)} chunks in {(time.time() - start) / 60:.1f} min")

    if args.verify:
        cached = [t for t in texts if cache.has(t)]
        if not cached:
            print("nothing cached to verify", file=sys.stderr)
            return 1
        sample = random.Random(0).sample(cached, min(args.verify, len(cached)))
        fresh = normalize(np.array(load_model().embed_documents(sample), dtype=np.float32))
        stored = np.stack([cache.get(t) for t in sample])
        sims = (fresh * stored).sum(axis=1)
        print(f"verify {len(sample)}: cosine(local CPU, cached) min {sims.min():.6f}, mean {sims.mean():.6f}")
        if sims.min() < 0.999:
            print("MISMATCH: cached vectors differ from this model; check the model revision", file=sys.stderr)
            return 1

    vecs = [cache.get(t) for t in texts if cache.has(t)]
    if vecs:
        norms = np.linalg.norm(np.stack(vecs), axis=1)
        assert np.stack(vecs).shape[1] == DIM
        print(f"vector norms: min {norms.min():.4f}, max {norms.max():.4f}")
    return 0 if not [t for t in texts if not cache.has(t)] else 2


if __name__ == "__main__":
    sys.exit(main())
