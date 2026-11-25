"""
Streams documents from FineWeb-Edu: high-quality educational web pages,
filtered by Hugging Face. "Streaming" means we read documents one by one over
the internet instead of downloading the whole 10-billion-token sample first.
"""

from datasets import load_dataset


def iter_documents(sample="sample-10BT"):
    """Yield one document (a string of text) at a time, forever in the same order.
    sample: "sample-10BT" (used for the 320M model) or "sample-100BT" (for 1B,
    which needs 20B tokens, more than the 10BT sample holds)."""
    ds = load_dataset(
        "HuggingFaceFW/fineweb-edu",
        name=sample,
        split="train",
        streaming=True,
    )
    for row in ds:
        yield row["text"]