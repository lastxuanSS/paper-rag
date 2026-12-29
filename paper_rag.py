"""Page-aware retrieval for a writing agent. All inference runs locally."""

import argparse
from contextlib import closing
from hashlib import sha256
import json
from pathlib import Path
import re
import sqlite3

# Synthetic notes; each triple is a document, a PDF page number and its text.
DEMO = [
    ("study.pdf", 2, "测试仅包含室温下的室内样本。\n\n采用低功耗模式时，采样间隔为十秒。"),
    ("review.pdf", 1, "比较传感器时应同时记录采样间隔和工作温度，避免混淆测试条件。"),
    ("notes.pdf", 3, "The standby setting reduces energy consumption during idle periods."),
]


def fuse(lexical, semantic, k=12, weights=(1.0, 0.8)):
    """Weighted reciprocal rank fusion of two ordered lists of chunk IDs."""
    scores, ranks = {}, {}
    for name, ids, weight in zip(("keyword", "e5"), (lexical, semantic), weights):
        for rank, idx in enumerate(ids, 1):
            ranks.setdefault(idx, {})[name] = rank
            scores[idx] = scores.get(idx, 0.0) + weight / (k + rank)
    return [(i, scores[i], ranks[i]) for i in sorted(scores, key=lambda x: (-scores[x], x))]


class E5:
    """multilingual-e5-small with mean pooling and unit normalization."""

    def __init__(self, model):
        import onnxruntime as ort
        from tokenizers import Tokenizer

        tokenizer = model.with_name("tokenizer.json")
        self.version = sha256(model.read_bytes() + tokenizer.read_bytes()).hexdigest()
        self.tokenizer = Tokenizer.from_file(str(tokenizer))
        self.tokenizer.no_truncation()
        self.tokenizer.no_padding()
        self.model = ort.InferenceSession(str(model), providers=["CPUExecutionProvider"])

    def encode(self, texts, role):
        import numpy as np

        batch = self.tokenizer.encode_batch([f"{role}: {t}" for t in texts])
        ids = [b.ids[:256] for b in batch]
        shape = (len(ids), max(map(len, ids)))
        tokens = np.full(shape, self.tokenizer.token_to_id("<pad>"), dtype=np.int64)
        mask = np.zeros_like(tokens)
        for i, row in enumerate(ids):
            tokens[i, :len(row)] = row
            mask[i, :len(row)] = 1
        values = {"input_ids": tokens, "attention_mask": mask,
                  "token_type_ids": np.zeros_like(tokens)}
        hidden = self.model.run(None, {x.name: values[x.name] for x in self.model.get_inputs()})[0]
        if hidden.ndim != 3 or hidden.shape[-1] != 384:
            raise ValueError("Expected token embeddings from multilingual-e5-small")
        pooled = (hidden * mask[:, :, None]).sum(1) / mask.sum(1, keepdims=True)
        return (pooled / np.linalg.norm(pooled, axis=1, keepdims=True)).astype("float32")


def split_page(text, encoder=None):
    """Keep page boundaries. Prefer paragraphs, then slide over long paragraphs."""
    for para in re.split(r"\n\s*\n", text):
        para = " ".join(para.split())
        if not para:
            continue
        if encoder is None:
            for start in range(0, len(para), 450):
                yield para[start:start + 550]
                if start + 550 >= len(para):
                    break
        else:
            offsets = encoder.tokenizer.encode(para, add_special_tokens=False).offsets
            for start in range(0, len(offsets), 152):
                window = offsets[start:start + 196]
                yield para[window[0][0]:window[-1][1]]
                if start + 196 >= len(offsets):
                    break


def pdf_pages(folder):
    import pymupdf

    for path in sorted(folder.rglob("*")):
        if not path.is_file() or path.is_symlink() or path.suffix.lower() != ".pdf":
            continue
        with pymupdf.open(path) as doc:
            for page in doc:
                yield path.relative_to(folder).as_posix(), page.number + 1, page.get_text(sort=True)


def build(db, pages, encoder=None):
    db.executescript("""
        CREATE TABLE settings(version TEXT);
        CREATE TABLE chunks(id INTEGER PRIMARY KEY, doc TEXT, page INT, seq INT,
                            text TEXT, vector BLOB, UNIQUE(doc,page,seq));
        CREATE VIRTUAL TABLE terms USING fts5(text, tokenize='trigram');
    """)
    db.execute("INSERT INTO settings VALUES (?)", (encoder.version if encoder else "",))
    count = 0
    for doc, page, text in pages:
        parts = list(split_page(text, encoder))
        for start in range(0, len(parts), 12):
            batch = parts[start:start + 12]
            vectors = encoder.encode(batch, "passage") if encoder else [None] * len(batch)
            for seq, (part, vector) in enumerate(zip(batch, vectors), start + 1):
                blob = vector.tobytes() if encoder else None
                row = db.execute("INSERT INTO chunks(doc,page,seq,text,vector) VALUES (?,?,?,?,?)",
                                 (doc, page, seq, part, blob))
                db.execute("INSERT INTO terms(rowid,text) VALUES (?,?)", (row.lastrowid, part))
                count += 1
    if not count:
        raise ValueError("No readable text. Check the directory or OCR scanned PDFs first.")
    db.commit()
    return count


def keyword_ids(db, terms, depth):
    # Rank exact term coverage, then use FTS5 scores to break ties.
    matches = {}
    for term in dict.fromkeys(t.strip() for t in terms if t.strip()):
        if len(term) < 3:
            rows = db.execute("SELECT id,0 FROM chunks WHERE instr(lower(text),lower(?))>0", (term,))
        else:
            literal = '"' + term.replace('"', '""') + '"'
            rows = db.execute("SELECT rowid,rank FROM terms WHERE terms MATCH ?", (literal,))
        for idx, rank in rows:
            count, score = matches.get(idx, (0, 0))
            matches[idx] = count + 1, score - rank
    return sorted(matches, key=lambda i: (-matches[i][0], -matches[i][1], i))[:depth]


def vector_ids(db, encoder, question, depth):
    import numpy as np

    if db.execute("SELECT version FROM settings").fetchone()[0] != encoder.version:
        raise ValueError("Rebuild in a new database with the same model and tokenizer.")
    query = encoder.encode([question], "query")[0]
    scores = [(idx, float(np.frombuffer(blob, dtype="float32") @ query))
              for idx, blob in db.execute("SELECT id,vector FROM chunks")]
    return [idx for idx, _ in sorted(scores, key=lambda pair: (-pair[1], pair[0]))[:depth]]


def search(db, question, keywords, encoder=None, limit=6):
    if limit < 1:
        raise ValueError("limit must be positive")
    depth = max(24, limit * 4)
    lexical = keyword_ids(db, keywords or question.split(), depth)
    semantic = vector_ids(db, encoder, question, depth) if encoder else []
    ranked = fuse(lexical, semantic)[:limit]
    hits = []
    for idx, score, ranks in ranked:
        doc, page, seq, text = db.execute(
            "SELECT doc,page,seq,text FROM chunks WHERE id=?", (idx,)).fetchone()
        before = db.execute("SELECT text FROM chunks WHERE doc=? AND page=? AND seq=?",
                            (doc, page, seq - 1)).fetchone()
        hits.append(dict(file=doc, page=page, chunk=seq, text=text,
                         previous=before[0] if before else None,
                         ranks=ranks, rrf=round(score, 6)))
    return hits


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="cmd", required=True)
    for cmd in ("demo", "build", "search"):
        p = sub.add_parser(cmd)
        p.add_argument("--model", type=Path, help="local E5 ONNX file beside tokenizer.json")
        if cmd != "demo":
            p.add_argument("database", type=Path)
        if cmd == "build":
            p.add_argument("folder", type=Path)
        if cmd == "search":
            p.add_argument("question")
            p.add_argument("--terms", nargs="+")
            p.add_argument("--limit", type=int, default=6)
    args = parser.parse_args()
    encoder = E5(args.model) if args.model else None
    if args.cmd == "build":
        # Publish only after the entire index has been built successfully.
        if args.database.exists():
            parser.error("Choose a new database path; existing files are never replaced.")
        with closing(sqlite3.connect(":memory:")) as db:
            count = build(db, pdf_pages(args.folder), encoder)
            args.database.touch(exist_ok=False)
            with closing(sqlite3.connect(args.database)) as target:
                db.backup(target)
        print(f"{count} chunks indexed")
        return
    if args.cmd == "demo":
        with closing(sqlite3.connect(":memory:")) as db:
            build(db, DEMO, encoder)
            hits = search(db, "低功耗模式下的采样间隔及测试条件是什么？",
                          ["低功耗模式", "采样间隔"], encoder, 2)
    else:
        uri = args.database.resolve().as_uri() + "?mode=ro"
        with closing(sqlite3.connect(uri, uri=True)) as db:
            hits = search(db, args.question, args.terms, encoder, args.limit)
    print(json.dumps({"mode": "hybrid" if encoder else "keyword", "evidence": hits},
                     ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
