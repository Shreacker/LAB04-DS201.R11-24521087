import torch
import torch.nn as nn
from typing import Tuple

from data_utils.vocab import Vocab

class Seq2seqLSTM(nn.Module):
    def __init__(
            self,
            d_model: int,
            n_encoder: int,
            n_decoder: int,
            dropout: int,
            vocab: Vocab
    ):
        super().__init__()

        self.vocab = vocab
        self.n_encoder = n_encoder
        self.n_decoder = n_decoder

        self.src_embedding = nn.Embedding(
            num_embeddings=vocab.total_src_tokens,
            embedding_dim=d_model,
            padding_idx=vocab.pad_idx
        )

        self.encoder = nn.LSTM(
            input_size=d_model,
            hidden_size=d_model,
            num_layers=n_encoder,
            batch_first=True,
            dropout=dropout,
            bidirectional=True
        )

        self.tgt_embedding = nn.Embedding(
            num_embeddings=vocab.total_tgt_tokens,
            embedding_dim=2*d_model,
            padding_idx=vocab.pad_idx
        )

        self.decoder = nn.LSTM(
            input_size=2*d_model,
            hidden_size=2*d_model,
            num_layers=n_decoder,
            batch_first=True,
            dropout=dropout,
            bidirectional=False
        )

        self.output_head = nn.Linear(
            in_features=2*d_model,
            out_features=vocab.total_tgt_tokens
        )
        self.loss = nn.CrossEntropyLoss(ignore_index=vocab.pad_idx)

    def encode(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        embedded_x = self.src_embedding(x)
        bs = embedded_x.shape[0]
        _, (h, c) = self.encoder(embedded_x)
        h = h.reshape(self.n_encoder, 2, bs, -1).permute(0, 2, 1, 3).reshape(self.n_encoder, bs, -1)
        c = c.reshape(self.n_encoder, 2, bs, -1).permute(0, 2, 1, 3).reshape(self.n_encoder, bs, -1)
        return h[:self.n_decoder].contiguous(), c[:self.n_decoder].contiguous()

    def forward(self, x: torch.Tensor, y: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        self.train()

        h, c = self.encode(x)
        _, tgt_len = y.shape
        logits = []

        for ith in range(tgt_len - 1):
            y_ith = y[:, ith].unsqueeze(-1)
            h, c = self.forward_step(y_ith, h, c)
            logit = self.output_head(h[-1])
            logits.append(logit.unsqueeze(1))

        logits = torch.cat(logits, dim=1)
        loss = self.loss(logits.reshape(-1, self.vocab.total_tgt_tokens), y[:, 1:].reshape(-1, ))

        return loss

    def forward_step(
            self,
            input_ids: torch.Tensor,
            h: torch.Tensor,
            c: torch.Tensor
    ):
        embedded_input = self.tgt_embedding(input_ids)
        _, (h, c) = self.decoder(embedded_input, (h, c))
        return h.contiguous(), c.contiguous()

    def predict(self, x: torch.Tensor, max_len: int = 100):
        self.eval()
        
        h, c = self.encode(x)
        bs = x.shape[0]
        y_ith = torch.zeros(bs, ).fill_(self.vocab.bos_idx).long().to(x.device)
        finished = torch.zeros_like(y_ith).bool()
        
        outputs = []
        for _ in range(max_len):
            h, c = self.forward_step(y_ith.unsqueeze(-1), h, c)
            logit = self.output_head(h[-1])

            y_ith = logit.argmax(dim=-1).long()
            y_ith = y_ith.masked_fill(finished, self.vocab.pad_idx)
            outputs.append(y_ith.unsqueeze(-1))
            finished = finished | (y_ith == self.vocab.eos_idx)

            if finished.all():
                break

        outputs = torch.cat(outputs, dim=-1)

        return outputs
