import numpy as np

from app.services.ingestion import Chunk
from app.services.vector_store import VectorStore


def test_vector_store_add_and_search():
    dim = 8
    store = VectorStore(dim=dim)

    chunks = [
        Chunk(id="1", text="invoice total is $500", image_path="", source="a.pdf", page=0),
        Chunk(id="2", text="cat sitting on a mat", image_path="", source="b.pdf", page=0),
    ]
    embeddings = np.array(
        [
            [1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        ],
        dtype="float32",
    )
    store.add(embeddings, chunks)

    query = np.array([0.9, 0.1, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], dtype="float32")
    results = store.search(query, k=1)

    assert len(results) == 1
    top_chunk, score = results[0]
    assert top_chunk.id == "1"
    assert score > 0.5


def test_vector_store_save_and_load(tmp_path):
    dim = 4
    store = VectorStore(dim=dim)
    chunk = Chunk(id="1", text="hello world", image_path="", source="a.pdf")
    store.add(np.array([[1.0, 0.0, 0.0, 0.0]], dtype="float32"), [chunk])

    store.save(str(tmp_path))
    loaded = VectorStore.load(str(tmp_path))

    assert loaded.index.ntotal == 1
    assert loaded.metadata[0].text == "hello world"
