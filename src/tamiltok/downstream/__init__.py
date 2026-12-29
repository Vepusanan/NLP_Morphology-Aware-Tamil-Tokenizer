"""Step 9: pretrain one small BERT per tokenizer, then fine-tune it on Tamil tasks.

    encoding   text -> ids with any of our tokenizers, word by word
    corpus     the MLM training text, encoded once per tokenizer and cached
    mlm        the masking collator, the model config and the resumable pretraining loop
    tasks      news classification, NER and sentiment datasets
    finetune   fine-tuning and scoring, including NER label alignment
    results    downstream.csv rows and the mean ± std summary

torch and transformers are imported only by the modules that need them.
"""
