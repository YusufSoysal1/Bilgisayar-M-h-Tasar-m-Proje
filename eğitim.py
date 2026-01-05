import pandas as pd
from datasets import Dataset
from transformers import (
    AutoTokenizer,
    AutoModelForSeq2SeqLM,
    DataCollatorForSeq2Seq,
    Seq2SeqTrainingArguments,
    Seq2SeqTrainer,
)
import torch
import os
CSV_PATH = r"C:\Users\yusuf\PycharmProjects\TF proje\egitim_verisi.csv"
BASE_MODEL = "csebuetnlp/mT5_multilingual_XLSum"
OUTPUT_DIR = "./benim_mt5_modelim"

EPOCHS = 3
BATCH_SIZE = 1
MAX_INPUT_LEN = 512
MAX_TARGET_LEN = 128


def main():

    print("GPU durumu:", torch.cuda.is_available())

    if not os.path.exists(CSV_PATH):
        print("HATA: CSV bulunamadı:", CSV_PATH)
        return

    df = pd.read_csv(CSV_PATH)

    INPUT_COL = "text"
    TARGET_COL = "summary"

    if INPUT_COL not in df.columns or TARGET_COL not in df.columns:
        print("HATA: CSV kolonları bulunamadı!", df.columns.tolist())
        return

    df = df[[INPUT_COL, TARGET_COL]].dropna()

    print("Toplam örnek sayısı:", len(df))

    dataset = Dataset.from_pandas(df)
    dataset = dataset.train_test_split(test_size=0.1, seed=42)
    train_ds = dataset["train"]
    eval_ds = dataset["test"]

    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL)
    model = AutoModelForSeq2SeqLM.from_pretrained(BASE_MODEL)

    if torch.cuda.is_available():
        model.to("cuda")

    def preprocess(batch):
        inputs = ["summarize: " + text for text in batch[INPUT_COL]]

        model_inputs = tokenizer(
            inputs,
            max_length=MAX_INPUT_LEN,
            truncation=True,
            padding="max_length",
        )

        labels = tokenizer(
            batch[TARGET_COL],
            max_length=MAX_TARGET_LEN,
            truncation=True,
            padding="max_length",
        )

        model_inputs["labels"] = labels["input_ids"]
        return model_inputs

    print("Tokenization başlıyor...")
    train_ds = train_ds.map(preprocess, batched=True)
    eval_ds = eval_ds.map(preprocess, batched=True)
    training_args = Seq2SeqTrainingArguments(
        output_dir=OUTPUT_DIR,
        per_device_train_batch_size=BATCH_SIZE,
        per_device_eval_batch_size=BATCH_SIZE,
        num_train_epochs=EPOCHS,
        learning_rate=5e-5,
        evaluation_strategy="epoch",
        save_strategy="epoch",
        predict_with_generate=True,
        fp16=torch.cuda.is_available(),
        logging_steps=10,
        save_total_limit=2,

        dataloader_num_workers=0,
        gradient_checkpointing=True,
    )

    data_collator = DataCollatorForSeq2Seq(tokenizer, model=model)

    trainer = Seq2SeqTrainer(
        model=model,
        args=training_args,
        train_dataset=train_ds,
        eval_dataset=eval_ds,
        data_collator=data_collator,
        tokenizer=tokenizer,
    )


    print("Eğitim başlıyor...")
    trainer.train()

    print("Model kaydediliyor:", OUTPUT_DIR)
    model.save_pretrained(OUTPUT_DIR)
    tokenizer.save_pretrained(OUTPUT_DIR)
    print("BİTTİ!")


if __name__ == "__main__":
    main()
