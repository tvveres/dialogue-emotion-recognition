import tempfile
from pathlib import Path
from zipfile import ZipFile

import hashlib
import json

def sha256(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()

def verify(folder):
    info = json.loads((folder / 'metrics.json').read_text())
    for name, digest in info['sha256'].items():
        assert sha256(folder / name) == digest, name
    return info

ARCHIVES = {
    "0": "f3defabb2b10f2e334930cd29b092fa44ecb19251dc8cb61c630ca1a5a368d4e",
    "1": "b1385c0f1fb0044929e871e0af0af1ed40f0abd3458e15fe1d800fab7d5667db",
    "3": "dc8e85b24abbeae81162fb5c2e62371b91dbf1442475f6bc199fb813f8a6b1d5",
    "5": "62d2b9edde1a37f204d6d02563c7ea99a0a6d288e574ac0a3bb51f47f6598f84"
}

def unpack(archive, k, dest):
    if sha256(archive) != ARCHIVES[str(k)]:
        raise ValueError(f"Проверьте файл {archive.name} для k={k}")
    with ZipFile(archive) as z:
        z.extractall(dest)
    folder = Path(dest) / f"k{k}"
    verify(folder)
    return folder

import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification

import argparse

parser = argparse.ArgumentParser(description="Распознавание эмоции в английской реплике")
parser.add_argument("--k", type=int, choices=[0, 1, 3, 5], default=5)
parser.add_argument("--history", default="I have some news. | You got the job!")
parser.add_argument("--text", default="Are you serious?")
args = parser.parse_args()
k = args.k
archive = Path(__file__).parent / f"MELD_k{k}.zip"
tmp = tempfile.TemporaryDirectory()
folder = unpack(archive, k, tmp.name)
info = verify(folder)
assert info["k"] == k
tokenizer = AutoTokenizer.from_pretrained(folder, local_files_only=True)
model = AutoModelForSequenceClassification.from_pretrained(folder, local_files_only=True).eval()
MAX_LENGTH = info["max_length"]
SEP, CLS = tokenizer.sep_token_id, tokenizer.cls_token_id

def pack_tokens(target_ids, history_ids):
    # Сначала резервируем место для текущей реплики.
    target_ids = target_ids[: MAX_LENGTH - 2]
    remaining = MAX_LENGTH - 2 - len(target_ids)
    kept = []
    for ids in reversed(history_ids):
        if len(ids) + 1 > remaining:
            break
        kept.append(ids)
        remaining -= len(ids) + 1
    context = [token for ids in reversed(kept) for token in [*ids, SEP]]
    return [CLS, *context, *target_ids, SEP]

@torch.inference_mode()
def predict(text, history):
    assert text.strip(), "Введите реплику"
    previous = history[-k:] if k else []
    ids = tokenizer(previous + [text.strip()], add_special_tokens=False)["input_ids"]
    tokens = torch.tensor([pack_tokens(ids[-1], ids[:-1])])
    scores = model(input_ids=tokens, attention_mask=torch.ones_like(tokens)).logits[0].softmax(0)
    for idx in scores.argsort(descending=True)[:3].tolist():
        print(f"{model.config.id2label[idx]:10s} {scores[idx]:.1%}")

print(f"Загружена модель k={k}")
predict(args.text, [x.strip() for x in args.history.split("|") if x.strip()])
tmp.cleanup()
