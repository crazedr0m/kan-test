from tokenizers import Tokenizer, models, pre_tokenizers, trainers, decoders

def build_tokenizer():
    tokenizer = Tokenizer(models.BPE(unk_token="<unk>"))
    tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tokenizer.decoder = decoders.ByteLevel()

    trainer = trainers.BpeTrainer(
        vocab_size=4096,
        special_tokens=["<pad>", "<unk>", "<bos>", "<eos>"],
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet()
    )
    tokenizer.train(["data/ml_dataset.txt"], trainer)
    tokenizer.save("data/py_kan_tok.json")
    print("Токенизатор успешно обучен и сохранён в data/py_kan_tok.json")

if __name__ == "__main__":
    build_tokenizer()
