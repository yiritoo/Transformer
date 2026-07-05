import torch
from torch.utils.data import Dataset


class BilingualDataset(Dataset):
    def __init__(self, dataset, src_tokenizer, tgt_tokenizer, src_language, tgt_language, seq_len):
        self.dataset = dataset
        self.src_tokenizer = src_tokenizer
        self.tgt_tokenizer = tgt_tokenizer
        self.src_language = src_language
        self.tgt_language = tgt_language
        self.seq_len = seq_len

        self.src_sos_id = src_tokenizer.token_to_id("[SOS]")
        self.src_eos_id = src_tokenizer.token_to_id("[EOS]")
        self.src_pad_id = src_tokenizer.token_to_id("[PAD]")

        self.tgt_sos_id = tgt_tokenizer.token_to_id("[SOS]")
        self.tgt_eos_id = tgt_tokenizer.token_to_id("[EOS]")
        self.tgt_pad_id = tgt_tokenizer.token_to_id("[PAD]")

        self.src_sos_token = torch.tensor([self.src_sos_id], dtype=torch.int64)
        self.src_eos_token = torch.tensor([self.src_eos_id], dtype=torch.int64)

        self.tgt_sos_token = torch.tensor([self.tgt_sos_id], dtype=torch.int64)
        self.tgt_eos_token = torch.tensor([self.tgt_eos_id], dtype=torch.int64)

    def __len__(self):
        return len(self.dataset)
    
    def __getitem__(self, idx):
        src_target_pair = self.dataset[idx]

        src_text = src_target_pair["translation"][self.src_language]
        tgt_text = src_target_pair["translation"][self.tgt_language]

        encoded_input_tokens = self.src_tokenizer.encode(src_text).ids
        decoded_output_tokens = self.tgt_tokenizer.encode(tgt_text).ids

        encoder_num_padding_tokens = self.seq_len - len(encoded_input_tokens) - 2
        decoder_num_padding_tokens = self.seq_len - len(decoded_output_tokens) - 1

        if encoder_num_padding_tokens < 0 or decoder_num_padding_tokens < 0:
            raise ValueError("Sentence is too long")

        encoder_input = torch.cat([
            self.src_sos_token,
            torch.tensor(encoded_input_tokens, dtype=torch.int64),
            self.src_eos_token,
            torch.tensor([self.src_pad_id] * encoder_num_padding_tokens, dtype=torch.int64)
        ])

        decoder_input = torch.cat([
            self.tgt_sos_token,
            torch.tensor(decoded_output_tokens, dtype=torch.int64),
            torch.tensor([self.tgt_pad_id] * decoder_num_padding_tokens, dtype=torch.int64)
        ])

        label = torch.cat([
            torch.tensor(decoded_output_tokens, dtype=torch.int64),
            self.tgt_eos_token,
            torch.tensor([self.tgt_pad_id] * decoder_num_padding_tokens, dtype=torch.int64)
        ])

        assert encoder_input.size(0) == self.seq_len
        assert decoder_input.size(0) == self.seq_len
        assert label.size(0) == self.seq_len

        return {
            "encoder_input": encoder_input,
            "decoder_input": decoder_input,

            "encoder_mask": (encoder_input != self.src_pad_id).unsqueeze(0).unsqueeze(0).int(),

            "decoder_mask": (
                (decoder_input != self.tgt_pad_id).unsqueeze(0).unsqueeze(0).int()
                & causal_mask(decoder_input.size(0))
            ),

            "label": label,
            "src_text": src_text,
            "tgt_text": tgt_text
        }


def causal_mask(size):
    mask = torch.triu(torch.ones(1, size, size), diagonal=1).type(torch.int)
    return mask == 0