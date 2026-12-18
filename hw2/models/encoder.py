import hashlib
import os
from pathlib import Path
from urllib.request import urlopen
import shutil
import numpy as np
from .data import CACHE

REV = "614241f622f53c4eeff9890bdc4f31cfecc418b3"
MODEL = "model_qint8_avx512_vnni.onnx"
SHA = {
    MODEL: "dd476dd0c2514e9b9be83aeb3853fac0763e0bdf4a71645407587d77c48a2d88",
    "tokenizer.json": "0b44a9d7b51c3c62626640cda0e2c2f70fdacdc25bbbd68038369d14ebdf4c39",
}
BASE = f"https://huggingface.co/intfloat/multilingual-e5-small/resolve/{REV}/onnx/"


def encoder_path(name):
    folder = Path(os.getenv("ZEN_ENCODER", CACHE / "encoder"))
    folder.mkdir(parents=True, exist_ok=True)
    file = folder / name
    if not file.exists():
        with urlopen(BASE + name, timeout=180) as src, open(file, "wb") as out:
            shutil.copyfileobj(src, out)
    if hashlib.sha256(file.read_bytes()).hexdigest() != SHA[name]:
        raise IOError(f"Не удалось проверить {file.name}. Скачай файл заново.")
    return file

def encode(data, limit=48):
    from tokenizers import Tokenizer
    import onnxruntime as rt

    texts = ["query: " + title + ". " + body[:300] for title, body in zip(data.title, data.body)]
    digest = hashlib.sha256((REV + str(limit) + "\n".join(texts)).encode()).hexdigest()[:16]
    cache_file = CACHE / ("e5_" + digest + ".npy")
    if cache_file.exists():
        return np.load(cache_file)
    tokenizer = Tokenizer.from_file(str(encoder_path("tokenizer.json")))
    tokenizer.enable_truncation(max_length=limit)
    tokenizer.enable_padding(pad_id=1, pad_token="<pad>")
    options = rt.SessionOptions()
    options.intra_op_num_threads = 3
    options.inter_op_num_threads = 1
    model = rt.InferenceSession(str(encoder_path(MODEL)), options, providers=["CPUExecutionProvider"])
    batches = []
    for i in range(0, len(texts), 32):
        batch = tokenizer.encode_batch(texts[i : i + 32])
        ids = np.array([text.ids for text in batch], np.int64)
        mask = np.array([text.attention_mask for text in batch], np.int64)
        hidden = model.run(None, dict(input_ids=ids, attention_mask=mask, token_type_ids=np.zeros_like(ids)))[0]
        mean = (hidden * mask[:, :, None].astype("float32")).sum(axis=1) / mask.sum(axis=1, keepdims=True)
        batches.append((mean / np.linalg.norm(mean, axis=1, keepdims=True)).astype("float32"))
    vectors = np.vstack(batches)
    np.save(cache_file, vectors)
    return vectors
