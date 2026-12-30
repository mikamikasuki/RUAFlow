"""Table 1 training and inference at 256 updates."""
from heldout import Engine, packed, getpaths, train_run, PeftModel, evaluate, head, SYMBOLS, HERE, write
from study import SEEDS

METHODS = "edges uniform shuffle relocate flat stage class original untimed ordinary".split()


def main():
    engine = Engine(getpaths())
    pool = packed(engine, "pool", 80)
    dev = packed(engine, "dev", 80)
    for method in METHODS:
        for seed in SEEDS:
            train_run(engine, pool, dev, method, seed, [256], .0008, 32, 16, "q_proj,v_proj", 0., "official")
    del pool, dev
    test = packed(engine, "test", 80)
    weights = head(engine)
    rows = []
    for method in METHODS:
        for seed in SEEDS:
            path = HERE / "official" / f"{method}_{seed}_256"
            model = PeftModel.from_pretrained(engine.lm, path, is_trainable=False, local_files_only=True)
            model.eval()
            pred = evaluate(engine, test, weights).argmax(1).tolist()
            rows.append(dict(name=method, seed=seed, pred="".join(SYMBOLS[i] for i in pred)))
            engine.lm = model.unload()
    write(HERE / "table1.csv", rows)
    engine.close()


if __name__ == "__main__":
    main()

