"""Call the exact Soup 0.78.0 functions used by the reference evaluator."""
from soup_cli.data.formats import format_to_messages
from soup_cli.data.loss_mask import build_assistant_only_labels


def encode_examples(examples, tokenizer, max_len):
    encoded = []
    for row in examples:
        messages = format_to_messages(row, "alpaca")["messages"]
        out = build_assistant_only_labels(messages, tokenizer, max_length=max_len)
        count = sum(x != -100 for x in out["labels"][1:])
        if count == 0:
            raise ValueError("an example has no assistant targets after truncation")
        encoded.append({**out, "answer_tokens": count})
    return encoded
