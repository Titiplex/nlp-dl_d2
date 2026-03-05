# -*- coding: utf-8 -*-

import torch
from torch import nn
from transformers import (BertForSequenceClassification, BertModel)


class BertFineTuneModel(nn.Module):
    def __init__(self, num_labels=2):
        super(BertFineTuneModel, self).__init__()
        self.plm = BertForSequenceClassification.from_pretrained('bert-base-uncased', num_labels=num_labels)
        self.loss = nn.CrossEntropyLoss()

        for param in self.plm.parameters():
            param.requires_grad = True

    def forward(self, input_ids, attention_mask):
        logits = self.plm(input_ids=input_ids, attention_mask=attention_mask, return_dict=True)['logits']
        return logits


class BertPrefixTuneModel(nn.Module):
    def __init__(self, num_labels=2, prefix_len=20):
        super().__init__()
        self.plm = BertModel.from_pretrained("bert-base-uncased")
        self.cls_head = nn.Linear(self.plm.config.hidden_size, num_labels)
        self.loss = nn.CrossEntropyLoss()

        self.prefix_len = prefix_len
        hidden = self.plm.config.hidden_size

        # Learnable "soft prompt" embeddings: (1, prefix_len, hidden)
        self.prefix_emb = nn.Parameter(torch.randn(1, prefix_len, hidden) * 0.02)

        # Freeze PLM
        for p in self.plm.parameters():
            p.requires_grad = False

    def forward(self, input_ids, attention_mask):
        """
        input_ids: (B, L)
        attention_mask: (B, L)
        """
        device = input_ids.device
        batch_size = input_ids.size(0)

        # Token embeddings for the original input
        tok_emb = self.plm.embeddings.word_embeddings(input_ids)  # (B, L, H)

        # Expand prefix to batch and prepend
        prefix_emb = self.prefix_emb.expand(batch_size, -1, -1).to(device)  # (B, P, H)
        inputs_embeds = torch.cat([prefix_emb, tok_emb], dim=1)  # (B, P+L, H)

        # Extend attention mask (prefix tokens are always attended)
        prefix_mask = torch.ones(batch_size, self.prefix_len, device=device, dtype=attention_mask.dtype)
        attention_mask = torch.cat([prefix_mask, attention_mask], dim=1)  # (B, P+L)

        outputs = self.plm(inputs_embeds=inputs_embeds, attention_mask=attention_mask, return_dict=True)
        reprs = outputs.pooler_output
        logits = self.cls_head(reprs)
        return logits
