"""Read original benchmark splits and construct aligned head and tail windows."""
import hashlib
import json
import re
from pathlib import Path

import numpy as np
import torch


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def verified(path, digest):
    with path.open("rb") as handle:
        actual = hashlib.file_digest(handle, "sha256").hexdigest()
    if actual != digest:
        raise ValueError(f"Unexpected SHA-256 for {path.name}. Check the dataset version.")
    return path


def metadata(dataset):
    return read(Path(__file__).resolve().parent / "data" / f"{dataset}.json")


def cail_knowledge(root, tokenizer):
    spec = metadata("cail")
    files = {name: read(verified(root / name, digest))
             for name, digest in spec["knowledge_sha256"].items()}
    charges = spec["labels"]["accusation"]
    articles = spec["labels"]["relevant_articles"]

    def normalize(text):
        return re.sub(r"[\[\]\s]", "", text).removesuffix("罪")

    definitions = {normalize(k): v for k, v in files["label_details/charge_details.json"].items()}
    links = {normalize(k): v for k, v in files["label2label/c2a_clean.json"].items()}
    law = files["label_details/law.json"]
    texts = [c + " " + definitions.get(normalize(c), {}).get("定义", "") for c in charges]
    texts += [a + " " + law[a] for a in articles]
    tokens = tokenizer(texts, max_length=128, truncation=True, padding=True, return_tensors="pt")
    matrix = torch.zeros(150, 121)
    for i, charge in enumerate(charges):
        for article in links[normalize(charge)]:
            matrix[i, articles.index(str(article))] = 1
    return len(tokenizer), tokens, matrix


def cail_rows(path, labels):
    charge = {label: i for i, label in enumerate(labels["accusation"])}
    article = {label: i + 150 for i, label in enumerate(labels["relevant_articles"])}
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            row = json.loads(line)
            meta = row["meta"]
            ids = [charge[str(name)] for name in meta["accusation"]]
            ids += [article[str(number)] for number in meta["relevant_articles"]]
            yield row["fact"], ids


def ecthr_rows(path):
    import pyarrow.parquet as pq

    for batch in pq.ParquetFile(path).iter_batches(batch_size=64, columns=["text", "labels"]):
        for row in batch.to_pylist():
            yield "\n".join(row["text"]), [i for i in row["labels"] if i >= 0]


def load_split(dataset, root, split, tokenizer):
    spec = metadata(dataset)
    info = spec["splits"][split]
    cail = dataset == "cail"
    if cail:
        path = root / info["file"]
    else:
        from huggingface_hub import hf_hub_download

        path = Path(hf_hub_download(spec["dataset"], info["file"], repo_type="dataset",
                                    revision=spec["revision"], cache_dir=str(root)))
    verified(path, info["sha256"])
    records = cail_rows(path, spec["labels"]) if cail else ecthr_rows(path)
    n = info["rows"]
    head = np.full((n, 512), tokenizer.pad_token_id, dtype=np.int32)
    tail = np.empty_like(head)
    length = np.zeros(n, dtype=np.int32)
    target = np.zeros((n, 271 if cail else 10), dtype=np.uint8)
    cls, sep = tokenizer.cls_token_id, tokenizer.sep_token_id
    for i, (text, indices) in enumerate(records):
        body = tokenizer.encode(text, add_special_tokens=False, truncation=False, verbose=False)
        length[i] = len(body) + 2
        head[i, :min(512, length[i])] = [cls, *body[:510], sep]
        tail[i] = [cls, *body[-510:], sep] if len(body) > 510 else head[i]
        target[i, indices] = 1
    if not length.all() or (length > 512).sum() != info["long"]:
        raise ValueError("Inconsistent row count or token lengths. Check the tokenizer.")
    if cail:
        multi = (target[:, :150].sum(1) > 1) | (target[:, 150:].sum(1) > 1)
        if multi.sum() != info["multi"]:
            raise ValueError("Check the CAIL label mapping.")
    else:
        expected = [info["support"][name] for name in spec["articles"]]
        if target.sum(0).tolist() != expected:
            raise ValueError("Check the ECtHR-A label order.")
    return head, tail, length, target


def batch(arrays, rows, device):
    head, tail, length, target = arrays
    sizes = length[rows]
    width = min(512, int(sizes.max())) if target.shape[1] == 271 else 512
    visible = np.arange(width)[None, :] < sizes[:, None]
    inputs = (head[rows, :width], visible, tail[rows], sizes)
    return tuple(torch.as_tensor(x, device=device, dtype=torch.long) for x in inputs), \
        torch.as_tensor(target[rows], device=device, dtype=torch.float32)
