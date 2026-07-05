import torch
import torch.nn as nn
from datasets import load_dataset
from tqdm import tqdm
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.trainers import WordLevelTrainer
from tokenizers.pre_tokenizers import Whitespace
from pathlib import Path
from dataset import BilingualDataset, causal_mask
from model import build_transformer
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter
from config import get_config, get_weights_path
import model
import torchmetrics

def greedy_decode(model, source, source_mask, src_tokenizer, tgt_tokenizer, max_len, device):
    sos_idx = tgt_tokenizer.token_to_id("[SOS]")
    eos_idx = tgt_tokenizer.token_to_id("[EOS]")

    encoder_output = model.encode(source, source_mask)

    decoder_input = torch.empty(1, 1).fill_(sos_idx).type_as(source).to(device)

    while True:
        if decoder_input.size(1) == max_len:
            break

        decoder_mask = causal_mask(decoder_input.size(1)).type_as(source_mask).to(device)

        out = model.decode(decoder_input, encoder_output, source_mask, decoder_mask)

        prob = model.project(out[:, -1])

        _, next_word = torch.max(prob, dim=1)
        next_word_id = next_word.item()

        decoder_input = torch.cat([
            decoder_input,
            torch.empty(1, 1).type_as(source).fill_(next_word_id).to(device)
        ], dim=1)

        if next_word_id == eos_idx:
            break

    return decoder_input.squeeze(0)

def run_validation(model, validation_dataset, src_tokenizer, tgt_tokenizer, max_len, device, print_msg, global_step, writer, num_examples=2):
    model.eval()
    count = 0
    
    source_texts= []
    expected= []
    predicted = []
    console_width = 80

    with torch.no_grad():
        for batch in validation_dataset:
            count += 1
            encoder_input = batch['encoder_input'].to(device)
            encoder_mask = batch['encoder_mask'].to(device)
            assert encoder_input.size(0)==1

            model_out = greedy_decode(model, encoder_input, encoder_mask, src_tokenizer, tgt_tokenizer, max_len, device)
            source_text = batch['src_text'][0]
            target_text = batch['tgt_text'][0]
            model_out_text = tgt_tokenizer.decode(model_out.detach().cpu().numpy())

            source_texts.append(source_text)
            expected.append(target_text)
            predicted.append(model_out_text)

            print_msg('-'*console_width)
            print_msg(f"{f'SOURCE: ':>12}{source_text}")
            print_msg(f"{f'TARGET: ':>12}{target_text}")
            print_msg(f"{f'PREDICTED: ':>12}{model_out_text}")

            if count == num_examples:
                print_msg('-'*console_width)
                break
    
    if writer:
        # Evaluate the character error rate
        # Compute the char error rate 
        metric = torchmetrics.CharErrorRate()
        cer = metric(predicted, expected)
        writer.add_scalar('validation cer', cer, global_step)
        writer.flush()

        # Compute the word error rate
        metric = torchmetrics.WordErrorRate()
        wer = metric(predicted, expected)
        writer.add_scalar('validation wer', wer, global_step)
        writer.flush()

        # Compute the BLEU metric
        metric = torchmetrics.BLEUScore()
        bleu = metric(predicted, expected)
        writer.add_scalar('validation BLEU', bleu, global_step)
        writer.flush()


def get_all_Sentences(dataset, language):
    for item in dataset:
        yield item['translation'][language]

def get_or_build_tokenizer(config, dataset, language):
    tokenizer_path = Path(config['tokenizer_file'].format(language))
    if not Path.exists(tokenizer_path):
        tokenizer = Tokenizer(WordLevel(unk_token="[UNK]"))
        tokenizer.pre_tokenizer = Whitespace()
        trainer = WordLevelTrainer(special_tokens=["[UNK]", "[PAD]", "[SOS]", "[EOS]"], min_frequency=2)
        tokenizer.train_from_iterator(get_all_Sentences(dataset, language), trainer=trainer)
        tokenizer.save(str(tokenizer_path))
    
    else:
        tokenizer = Tokenizer.from_file(str(tokenizer_path))
    return tokenizer

def get_dataset(config):
    dataset = load_dataset(
        "Helsinki-NLP/opus_books",
        f"{config['language_src']}-{config['language_tgt']}",
        split="train"
    )

    # Building tokenizers
    src_tokenizer = get_or_build_tokenizer(config, dataset, config["language_src"])
    tgt_tokenizer = get_or_build_tokenizer(config, dataset, config["language_tgt"])

    # Remove sentence pairs that are too long for seq_len
    def is_valid_length(item):
        src_ids = src_tokenizer.encode(item["translation"][config["language_src"]]).ids
        tgt_ids = tgt_tokenizer.encode(item["translation"][config["language_tgt"]]).ids

        return (
            len(src_ids) <= config["seq_len"] - 2
            and len(tgt_ids) <= config["seq_len"] - 1
        )

    dataset = dataset.filter(is_valid_length)
    dataset = dataset.select(range(min(50000, len(dataset))))

    train_dataset_size = int(0.9 * len(dataset))
    val_dataset_size = len(dataset) - train_dataset_size
    train_dataset, val_dataset = torch.utils.data.random_split(
        dataset,
        [train_dataset_size, val_dataset_size]
    )

    train_dataset = BilingualDataset(
        train_dataset,
        src_tokenizer,
        tgt_tokenizer,
        config["language_src"],
        config["language_tgt"],
        config["seq_len"]
    )

    val_dataset = BilingualDataset(
        val_dataset,
        src_tokenizer,
        tgt_tokenizer,
        config["language_src"],
        config["language_tgt"],
        config["seq_len"]
    )

    max_len_src = 0
    max_len_tgt = 0

    for item in dataset:
        src_ids = src_tokenizer.encode(item["translation"][config["language_src"]]).ids
        tgt_ids = tgt_tokenizer.encode(item["translation"][config["language_tgt"]]).ids
        max_len_src = max(max_len_src, len(src_ids))
        max_len_tgt = max(max_len_tgt, len(tgt_ids))
    
    print(f"Max source length after filtering: {max_len_src}")
    print(f"Max target length after filtering: {max_len_tgt}")
    print(f"Dataset size after filtering: {len(dataset)}")

    train_dataloader = DataLoader(
        train_dataset,
        batch_size=config["batch_size"],
        shuffle=True
    )

    val_dataloader = DataLoader(
        val_dataset,
        batch_size=1,
        shuffle=False
    )

    return train_dataloader, val_dataloader, src_tokenizer, tgt_tokenizer


def get_model(config, src_vocab_size, tgt_vocab_size):
    transformer = build_transformer(
        src_vocab_size=src_vocab_size,
        tgt_vocab_size=tgt_vocab_size,
        src_seq_len=config["seq_len"],
        tgt_seq_len=config["seq_len"],
        d_model=config["d_model"],
        N=2,
        h=4,
        d_ff=512,
        dropout=0.1
    )
    return transformer

def train_model(config):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    Path(config['model_folder']).mkdir(parents=True, exist_ok=True)

    train_dataloader, val_dataloader, src_tokenizer, tgt_tokenizer = get_dataset(config)
    model = get_model(config, len(src_tokenizer.get_vocab()), len(tgt_tokenizer.get_vocab())).to(device)
    writer = SummaryWriter(log_dir=config['name'])

    optimizer = torch.optim.Adam(model.parameters(), lr=config['learning_rate'], eps= 1e-9)
    
    initial_epoch = 0
    global_step = 0
    if config['preload'] is not None:
        model_filename = get_weights_path(config, config['preload'])
        print(f"Loading model from {model_filename}")
        state = torch.load(model_filename, map_location=device)
        initial_epoch = state['epoch'] + 1
        optimizer.load_state_dict(state['optimizer'])
        global_step = state['global_step']

    loss_fn = nn.CrossEntropyLoss(ignore_index=tgt_tokenizer.token_to_id("[PAD]"), label_smoothing=0.1)
    for epoch in range(initial_epoch, config['num_epochs']):
        model.train()
        batch_iterator = tqdm(train_dataloader, desc=f"processing epoch {epoch:02d}")
        for batch in batch_iterator:

            encoder_input = batch['encoder_input'].to(device)
            decoder_input = batch['decoder_input'].to(device)
            encoder_mask = batch['encoder_mask'].to(device)
            decoder_mask = batch['decoder_mask'].to(device)

            encoder_output = model.encode(encoder_input, encoder_mask)
            decoder_output = model.decode(decoder_input, encoder_output, encoder_mask, decoder_mask)
            proj_output = model.project(decoder_output)
            label = batch['label'].to(device)
            loss = loss_fn(proj_output.view(-1, tgt_tokenizer.get_vocab_size()), label.view(-1))
            batch_iterator.set_postfix(loss=loss.item())

            writer.add_scalar("train loss", loss.item(), global_step)
            writer.flush()

            loss.backward()
            optimizer.step()
            optimizer.zero_grad()
            global_step += 1

        run_validation(model, val_dataloader, src_tokenizer, tgt_tokenizer, config["seq_len"], device, lambda msg: batch_iterator.write(msg), global_step, writer)
        model_filename = get_weights_path(config, str(epoch))
        torch.save({
            'epoch': epoch,
            'model_state_dict': model.state_dict(),
            'optimizer': optimizer.state_dict(),
            'global_step': global_step
        }, model_filename)

if __name__ == "__main__":
    config = get_config()
    train_model(config)