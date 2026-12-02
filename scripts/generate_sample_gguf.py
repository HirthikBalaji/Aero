"""Generates a valid minimal GGUF v3 artifact for end-to-end `aero run model.gguf` testing."""

from __future__ import annotations

import argparse
import struct
from pathlib import Path


def _pack_str(s: str) -> bytes:
    b = s.encode("utf-8")
    return struct.pack("<Q", len(b)) + b


def write_sample_gguf(path: Path, name: str = "aero-tiny-llama-1.5b-q4km", params_m: float = 1500.0) -> None:
    kv_entries: list[tuple[str, int, bytes]] = [
        ("general.architecture", 8, _pack_str("llama")),
        ("general.name", 8, _pack_str(name)),
        ("general.file_type", 4, struct.pack("<I", 15)),  # Q4_K_M
        ("llama.context_length", 4, struct.pack("<I", 8192)),
        ("llama.embedding_length", 4, struct.pack("<I", 2048)),
        ("llama.block_count", 4, struct.pack("<I", 24)),
        ("llama.attention.head_count", 4, struct.pack("<I", 16)),
        ("llama.attention.head_count_kv", 4, struct.pack("<I", 8)),
        ("aero.parameter_count_millions", 6, struct.pack("<f", params_m)),
    ]

    buf = bytearray()
    buf.extend(b"GGUF")
    buf.extend(struct.pack("<I", 3))  # GGUF v3
    buf.extend(struct.pack("<Q", 0))  # 0 tensor descriptors (header-only test artifact)
    buf.extend(struct.pack("<Q", len(kv_entries)))

    for k, vtype, vbytes in kv_entries:
        buf.extend(_pack_str(k))
        buf.extend(struct.pack("<I", vtype))
        buf.extend(vbytes)

    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(bytes(buf))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", default="configs/sample_llama_1.5b.gguf")
    p.add_argument("--params-m", type=float, default=1500.0)
    args = p.parse_args()
    write_sample_gguf(Path(args.out), params_m=args.params_m)
    print(f"Wrote valid GGUF v3 metadata artifact to {args.out}")
