"""CMW-Net with a shared encoder and task-specific label queries."""
import copy

import torch
from torch import nn
from torch.nn import functional as F
from transformers import AutoModel


def tail_visibility(lengths):
    """True for new tail tokens and SEP. Only called for L > 512."""
    overlap = (1020 - (lengths - 2)).clamp_min(0)
    positions = torch.arange(512, device=lengths.device)
    return positions[None, :] > overlap[:, None]


def decoder(depth, width):
    return nn.ModuleList(
        nn.TransformerDecoderLayer(256, 4, width, dropout=0.1, batch_first=True)
        for _ in range(depth)
    )


def replay_cail_initialization():
    """Replay the RNG draws from two discarded constructor blocks.

    In the original CAIL setup, these provisional blocks were replaced
    before training. Only their effect on CPU initialization matters.
    """
    for _ in range(2):
        enc = nn.TransformerEncoderLayer(256, 4, 2048)
        dec = nn.TransformerDecoderLayer(256, 4, 2048)
        for block in (enc, dec, copy.deepcopy(dec)):
            for param in block.parameters():
                if param.ndim > 1:
                    nn.init.xavier_uniform_(param)


class LabelHead(nn.Module):
    def __init__(self, size):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(size, 256))
        self.bias = nn.Parameter(torch.empty(size))
        nn.init.uniform_(self.weight, -1 / 16, 1 / 16)
        nn.init.uniform_(self.bias, -1 / 16, 1 / 16)

    def forward(self, query):
        return (query.float() * self.weight).sum(-1) + self.bias


class CMWNet(nn.Module):
    def __init__(self, encoder_path, multi_window, knowledge=None):
        super().__init__()
        self.multi_window = multi_window
        self.cail = knowledge is not None
        self.encoder = AutoModel.from_pretrained(
            encoder_path, local_files_only=True, add_pooling_layer=self.cail,
            attn_implementation="sdpa",
        )
        self.projection = nn.Linear(768, 256)
        if self.cail:
            vocab_size, tokens, mapping = knowledge
            self.definition_embedding = nn.Embedding(vocab_size, 256)
            self.definition_encoder = nn.TransformerEncoderLayer(
                256, 8, 2048, dropout=0.1, batch_first=True
            )
            self.register_buffer("ids", tokens["input_ids"])
            self.register_buffer("valid", tokens["attention_mask"].bool())
            self.register_buffer("mapping", mapping)
            replay_cail_initialization()
            self.heads = nn.ModuleList([LabelHead(150), LabelHead(121)])
            self.decoders = nn.ModuleList([decoder(4, 2048), decoder(4, 2048)])
        else:
            self.queries = nn.Parameter(torch.empty(10, 256))
            nn.init.normal_(self.queries, std=0.02)
            self.decoders = nn.ModuleList([decoder(2, 1024)])
            self.heads = nn.ModuleList([LabelHead(10)])
        if multi_window:
            self.seg_head = nn.Parameter(torch.zeros(256))
            self.seg_tail = nn.Parameter(torch.zeros(256))

    def encode(self, ids, mask):
        hidden = self.encoder(input_ids=ids, attention_mask=mask).last_hidden_state
        return self.projection(hidden)

    def label_queries(self, task):
        if not self.cail:
            return self.queries
        index = slice(0, 150) if task == 0 else slice(150, None)
        valid = self.valid[index]
        hidden = self.definition_encoder(
            self.definition_embedding(self.ids[index]), src_key_padding_mask=~valid
        )
        return (hidden * valid.unsqueeze(-1)).sum(1) / valid.sum(1, keepdim=True)

    def forward(self, head, mask, tail, lengths):
        h = self.encode(head, mask)
        if self.multi_window:
            h = h + self.seg_head
            short = torch.where(lengths <= 512)[0]
            long = torch.where(lengths > 512)[0]
            groups = []
            if len(short):
                groups.append((short, h[short], mask[short].bool()))
            if len(long):
                # Preserve the entire local tail context during encoding.
                t = self.encode(tail[long], torch.ones_like(tail[long])) + self.seg_tail
                visible = torch.cat([mask[long].bool(), tail_visibility(lengths[long])], 1)
                groups.append((long, torch.cat([h[long], t], 1), visible))
        else:
            groups = [(torch.arange(len(head), device=h.device), h, mask.bool())]

        outputs = []
        for index, (layers, classifier) in enumerate(zip(self.decoders, self.heads)):
            queries = self.label_queries(index)
            result = torch.zeros((len(head), len(queries)), device=h.device)
            for rows, memory, visible in groups:
                q = queries.unsqueeze(0).expand(len(rows), -1, -1)
                for layer in layers:
                    q = layer(q, memory, memory_key_padding_mask=~visible)
                result = result.index_copy(0, rows, classifier(q))
            outputs.append(result)
        return torch.cat(outputs, dim=1)

    def loss(self, logits, targets):
        bce = F.binary_cross_entropy_with_logits
        if not self.cail:
            return bce(logits, targets)
        charge, article = logits.split([150, 121], dim=1)
        supervised = bce(charge, targets[:, :150]) + bce(article, targets[:, 150:])
        ci = self.mapping.sum(1) > 0
        ai = self.mapping.sum(0) > 0
        matrix = self.mapping[ci][:, ai]
        c, a = charge[:, ci], article[:, ai]

        def divergence(projected, target):
            return F.kl_div(projected.log_softmax(-1), target.softmax(-1),
                            reduction="none").mean()

        return supervised + 0.5 * (divergence(a @ matrix.T, c) + divergence(c @ matrix, a))
