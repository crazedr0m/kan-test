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
    tokenizer.train(["ml_dataset.txt"], trainer)
    tokenizer.save("py_kan_tok.json")
    print("Токенизатор успешно обучен и сохранён в py_kan_tok.json")

if __name__ == "__main__":
    build_tokenizer()
