import torch
import torch.nn as nn
from typing import Tuple

from data_utils.vocab import Vocab

class Seq2seqLSTM(nn.Module):
    def __init__(self,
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
            input_size = d_model,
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

        self.W_a = nn.Linear(
            in_features=2*d_model,
            out_features=2*d_model,
            bias=False
        )

        self.W_c = nn.Linear(
            in_features=4*d_model,
            out_features=2*d_model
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

    def encode(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        embedded_x = self.src_embedding(x)
        bs = embedded_x.shape[0]
        enc_outputs, (h, c) = self.encoder(embedded_x)
        h = h.reshape(self.n_encoder, 2, bs, -1).permute(0, 2, 1, 3).reshape(self.n_encoder, bs, -1)
        c = c.reshape(self.n_encoder, 2, bs, -1).permute(0, 2, 1, 3).reshape(self.n_encoder, bs, -1)
        return enc_outputs, h[:self.n_decoder].contiguous(), c[:self.n_decoder].contiguous()

    def forward(self, x: torch.Tensor, y: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        self.train()

        enc_outputs, h, c = self.encode(x)
        src_mask = (x == self.vocab.pad_idx)

        # teacher-forcing mechanism
        _, tgt_len = y.shape
        logits = []

        for ith in range(tgt_len - 1):
            y_ith = y[:, ith].unsqueeze(-1)
            logit, h, c = self.forward_step(y_ith, enc_outputs, src_mask, h, c)
            logits.append(logit.unsqueeze(1))

        logits = torch.cat(logits, dim=1)
        loss = self.loss(logits.reshape(-1, self.vocab.total_tgt_tokens), y[:, 1:].reshape(-1, ))

        return loss

    def aligning(self, query: torch.Tensor, k_v: torch.Tensor, src_mask: torch.Tensor):
        '''
            query: (bs, dim)
            k_v: (bs, len, dim)
            src_mask: (bs, len)
        '''
        scores = torch.bmm(self.W_a(k_v), query.unsqueeze(-1)).squeeze(-1)
        scores = scores.masked_fill(src_mask, float('-inf'))
        a = nn.functional.softmax(scores, dim=-1)
        context = torch.bmm(a.unsqueeze(1), k_v).squeeze(1)

        return context

    def forward_step(
            self,
            input_ids: torch.Tensor,
            enc_outputs: torch.Tensor,
            src_mask: torch.Tensor,
            h: torch.Tensor,
            c: torch.Tensor
        ):

        embedded_input = self.tgt_embedding(input_ids)
        _, (h, c) = self.decoder(embedded_input, (h, c))
        context = self.aligning(h[-1], enc_outputs, src_mask)
        attn_hidden = torch.tanh(self.W_c(torch.cat([context, h[-1]], dim=-1)))
        logit = self.output_head(attn_hidden)

        return logit, h.contiguous(), c.contiguous()

    def predict(self, x: torch.Tensor, max_len: int = 100):
        self.eval()

        enc_outputs, h, c = self.encode(x)
        src_mask = (x == self.vocab.pad_idx)
        bs = x.shape[0]
        y_ith = torch.zeros(bs, ).fill_(self.vocab.bos_idx).long().to(x.device) # (bs, 1)
        finished = torch.zeros_like(y_ith).bool()
        
        outputs = []
        for _ in range(max_len):
            logit, h, c = self.forward_step(y_ith.unsqueeze(-1), enc_outputs, src_mask, h, c)
            y_ith = logit.argmax(dim=-1).long() # (bs, )
            y_ith = y_ith.masked_fill(finished, self.vocab.pad_idx)
            outputs.append(y_ith.unsqueeze(-1))
            finished = finished | (y_ith == self.vocab.eos_idx)

            if finished.all():
                break

        outputs = torch.cat(outputs, dim=-1)

        return outputs # (bs, length)
