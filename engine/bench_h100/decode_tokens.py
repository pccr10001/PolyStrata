#!/home/ubuntu/.venv/bin/python3
"""Decode comma-separated token IDs from strata-poly using RedSnow's tokenizer."""
import sys
from transformers import AutoTokenizer

TOK_DIR = "/home/ubuntu/model/Blackfrost-AI/RED-SNOW-5.3-FLASH-FP8"

def main():
    raw = sys.argv[1] if len(sys.argv) > 1 else sys.stdin.read().strip()
    ids = [int(x) for x in raw.strip().split(",") if x.strip()]
    tok = AutoTokenizer.from_pretrained(TOK_DIR)
    print(f"=== Decoded {len(ids)} tokens ===")
    print(tok.decode(ids, skip_special_tokens=False))

if __name__ == "__main__":
    main()
