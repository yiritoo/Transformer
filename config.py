from pathlib import Path

def get_config():
    return {
        "batch_size": 16,
        "num_epochs": 10,
        "learning_rate": 0.0001,
        "seq_len": 128,
        "d_model": 256,
        "language_src": "en",
        "language_tgt": "fr",
        "model_folder": "weights",
        "model_filename": "transformer_model",
        "preload": None,
        "tokenizer_file": "tokenizer_{0}.json",
        "name": "runs/tmodel"
    }

def get_weights_path(config, epoch: str):
    model_folder = config['model_folder']
    model_basename = config['model_filename']
    model_filename = f"{model_basename}{epoch}.pt"
    return Path(model_folder) / model_filename
