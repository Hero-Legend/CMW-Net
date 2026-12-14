# CMW-Net

Conditional multi-window cross-attention for multi-label legal judgment prediction.

One BERT encoder reads the first 510 body tokens of every document. If the
document is longer, the same encoder also reads the last 510 body tokens.
Label queries attend to both windows in one decoding pass per task. The
decoder masks the second CLS token and overlapping body positions **after**
encoding. Documents longer than 1,020 body tokens have an uncovered middle.

## Files

| File | Contents |
| --- | --- |
| [model.py](model.py) | Shared encoder, overlap mask, label-query decoders and training objectives |
| [data.py](data.py) | Split verification, token windows, labels and cross-task mapping |
| [run.py](run.py) | Training, validation checkpoint selection and inference |
| [data/cail.json](data/cail.json) | Ordered charge and article vocabularies, split sizes and file checksums |
| [data/ecthr.json](data/ecthr.json) | Dataset revision, article order, label support and split checksums |

## Setup

Use Python 3.11 and install PyTorch for your platform, then run
`python -m pip install -r requirements.txt`. The runner uses BF16 on a
compatible CUDA device and FP32 on CPU. Store inputs and outputs outside
the source tree. The paths below are examples.

## Data

The repository contains the data specifications and label inventories.
Case narratives and pretrained weights stay with their original providers.
The loader checks SHA-256 before reading each split. Preserve the original
file bytes, row order and label order.

### ECtHR-A

The loader retrieves individual Parquet files from
[LexGLUE](https://huggingface.co/datasets/coastalcph/lex_glue/tree/c23fdff1a6bf74e0e1a71cb86f1e781d37da888c/ecthr_a)
on demand. It joins paragraphs with newlines and retains cases with no
positive labels. The model has ten outputs. Validation derives a separate
no-violation indicator for each empty prediction or target.

```bash
hf download google-bert/bert-base-uncased --revision 86b5e0934494bd15c9632b12f734a8a67f723594 \
  --include config.json tokenizer.json tokenizer_config.json vocab.txt model.safetensors \
  --local-dir ../encoders/english
python run.py train ecthr --data ../inputs/lexglue --encoder ../encoders/english \
  --checkpoint ../runs/ecthr.pt
python run.py predict ecthr --data ../inputs/lexglue --encoder ../encoders/english \
  --checkpoint ../runs/ecthr.pt --output ../runs/ecthr.npy
```

### CAIL2018

Obtain the CAIL2018 splits and knowledge resources linked by
[K-LJP](https://github.com/LIANG-star177/KLJP). Use the released
130,428 / 16,303 / 16,304 split. Each JSON line contains `fact` and
`meta`, with `accusation` and `relevant_articles` under `meta`.
Place the files in this layout.

```text
../inputs/cail/
    train.json
    valid.json
    test.json
../inputs/knowledge/
    label2id/a2i_clean.json
    label2id/c2i_clean.json
    label2label/c2a_clean.json
    label_details/charge_details.json
    label_details/law.json
```

```bash
hf download google-bert/bert-base-chinese \
  --include config.json tokenizer.json tokenizer_config.json vocab.txt model.safetensors \
  --local-dir ../encoders/chinese
python run.py train cail --data ../inputs/cail --knowledge ../inputs/knowledge \
  --encoder ../encoders/chinese --checkpoint ../runs/cail.pt
python run.py predict cail --data ../inputs/cail --knowledge ../inputs/knowledge \
  --encoder ../encoders/chinese --checkpoint ../runs/cail.pt --output ../runs/cail.npy
```

CAIL uses separate decoders for charges and statutory articles. The
definition queries and alignment objective follow the K-LJP design.
Validation averages micro and macro F1 over the two tasks.

## Inference

Training reads only train and validation. Prediction defaults to validation.
Use `--split test` only after fixing the checkpoint. Each output row contains
native logits in source order. Apply `logits > 0` to select labels. CAIL
places the 150 charge logits before the 121 article logits. ECtHR-A uses
the ten articles in the order given in its data file.
