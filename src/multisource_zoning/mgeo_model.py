"""The paper's two-sided GIS/text cross-encoder, adapted to school membership."""
import json
import math

import numpy as np
import torch
from torch import nn
from transformers import BertConfig, BertModel

from .mgeo_inputs import FEATURES


class GisEmbeddings(nn.Module):
    """Same parameter names and summed absolute/relative bbox embeddings as MGeo."""
    def __init__(self, cfg):
        super().__init__()
        width = cfg.hidden_size
        self.word_embeddings = nn.Embedding(cfg.vocab_size, width, padding_idx=0)
        self.position_embeddings = nn.Embedding(cfg.max_position_embeddings, width)
        self.token_type_embeddings = nn.Embedding(cfg.type_vocab_size, width, padding_idx=0)
        self.rel_type_embeddings = nn.Embedding(cfg.rel_type_vocab_size, width, padding_idx=0)
        for field in ("absolute_x", "absolute_y", "relative_x", "relative_y"):
            setattr(self, field + "_embeddings", nn.Embedding(getattr(cfg, field + "_vocab_size"), width, padding_idx=0))
        self.LayerNorm = nn.LayerNorm(width, eps=cfg.layer_norm_eps)
        self.dropout = nn.Dropout(cfg.hidden_dropout_prob)

    def forward(self, geo):
        hidden = self.word_embeddings(geo[..., 0]) + self.token_type_embeddings(geo[..., 1])
        hidden = hidden + self.position_embeddings(torch.arange(geo.shape[1], device=geo.device))
        hidden = hidden + self.rel_type_embeddings(geo[..., 2])
        for field, index in (("absolute_x", 3), ("absolute_y", 4), ("absolute_x", 5), ("absolute_y", 6),
                             ("relative_x", 7), ("relative_y", 8), ("relative_x", 9), ("relative_y", 10)):
            hidden = hidden + getattr(self, field + "_embeddings")(geo[..., index])
        return self.dropout(self.LayerNorm(hidden))


def config(path):
    cfg = BertConfig.from_dict(json.loads(path.read_bytes()))
    cfg._attn_implementation = "sdpa"
    cfg.output_hidden_states = False
    return cfg


def encode(body, embeddings, valid):
    # Native ranker passes the concatenation directly to the BERT encoder. Calling
    # BertModel(inputs_embeds=...) would add word positions and LayerNorm a second time.
    attention = (~valid[:, None, None, :]).to(embeddings.dtype) * torch.finfo(embeddings.dtype).min
    return body.encoder(embeddings, attention_mask=attention, return_dict=False)[0]


class ZoningMGeo(nn.Module):
    def __init__(self, assets):
        super().__init__()
        gc = config(assets / "gis_config.json")
        tc = config(assets / "bert_config.json")
        self.gis_encoder = BertModel(gc, add_pooling_layer=False)
        self.gis_encoder.embeddings = GisEmbeddings(gc)
        self.gis_encoder.requires_grad_(False)
        self.text_encoder = BertModel(tc, add_pooling_layer=True)
        self.gis_type = nn.Embedding(2, gc.hidden_size)
        self.gis2text = nn.Linear(gc.hidden_size, tc.hidden_size)
        self.myclassifier = nn.Linear(tc.hidden_size, 1)
        self.spatial_head = nn.Sequential(nn.Linear(len(FEATURES), 32), nn.GELU(), nn.Linear(32, 1))

    def load_paper(self, state, base_pooler=None):
        expected = dict(self.named_parameters())
        found = {k.replace("bert.", ""): v for k, v in state.items() if k.replace("bert.", "") in expected}
        if base_pooler:
            for key, val in base_pooler.items():
                found.setdefault(key, val)
        missing = [k for k in expected if k not in found]
        task_init = ("gis_type.", "myclassifier.", "spatial_head.", "text_encoder.pooler.")
        if any(not k.startswith(task_init) for k in missing):
            raise ValueError(f"Missing pretrained encoder parameters: {missing}")
        self.load_state_dict(found, strict=False)
        return {"loaded_parameters": len(found), "loaded_elements": sum(t.numel() for t in found.values()),
                "initialized_for_task": missing}

    @torch.no_grad()
    def geographic_context(self, raw):
        self.gis_encoder.eval()
        raw = torch.as_tensor(raw, device=next(self.parameters()).device)
        mask = raw[..., 0] != 0
        features = []
        for g, valid in zip(raw.split(128), mask.split(128)):
            embedding = self.gis_encoder.embeddings(g)
            features.append(encode(self.gis_encoder, embedding, valid).to(torch.float16))
        return torch.cat(features), mask

    def forward(self, ids, qmap, smap, qmask, smask, spatial):
        hidden = self.text_encoder.embeddings(input_ids=ids)
        q = self.gis2text(qmap.to(hidden.dtype) + self.gis_type.weight[1])
        s = self.gis2text(smap.to(hidden.dtype) + self.gis_type.weight[0])
        merged = torch.cat([hidden, q, s], dim=1)
        valid = torch.cat([ids != 0, qmask, smask], dim=1)
        states = encode(self.text_encoder, merged, valid)
        pooled = self.text_encoder.pooler(states)
        return (self.myclassifier(pooled) + self.spatial_head(spatial)).squeeze(-1)


class PairBatches:
    def __init__(self, public, device, cls_id, sep_id):
        self.data = public
        self.device = device
        self.cls_id = cls_id
        self.sep_id = sep_id
        self.q_lengths = np.asarray([len(q) for q in public.q_tokens])
        self.s_lengths = np.asarray([len(n) + len(p) for n, p in zip(public.s_tokens, public.policy_tokens)])
        self.spatial = torch.as_tensor(public.spatial, device=device)
        self.maps = None

    def cache_maps(self, model):
        self.maps = (*model.geographic_context(self.data.q_gis), *model.geographic_context(self.data.s_gis))

    def batching(self, q, s, training, rng=None):
        lengths = self.q_lengths[q] + self.s_lengths[s] + 3 + 2 * self.data.q_gis.shape[1]
        # Bucket by length; permute examples in each training bucket and shuffle batches across districts.
        sort_value = lengths if not training else lengths // 24 + rng.random(len(q))
        order = np.argsort(sort_value, kind="stable")
        batches = []
        budget, limit = (1400, 20) if training else (6000, 96)
        pos = len(order)
        while pos:
            n = max(1, min(limit, budget // int(lengths[order[pos-1]] + (24 if training else 0))))
            left = max(0, pos - n)
            batches.append(order[left:pos])
            pos = left
        return batches

    def logits(self, model, qi, si, perturb=False):
        texts, owners = [], []
        for k, (q, s) in enumerate(zip(qi, si)):
            query = self.data.q_tokens[q]
            name = self.data.s_tokens[s]
            clauses = self.data.policy_tokens[s]
            capacity = 512 - len(query) - len(name) - 3
            if capacity < 1:
                raise ValueError("Query and school identity exceed the model text window")
            for start in range(0, max(1, len(clauses)), capacity):
                texts.append([self.cls_id, *query, self.sep_id, *name, *clauses[start:start+capacity], self.sep_id])
                owners.append(k)
        pad = min(512, math.ceil(max(map(len, texts)) / 8) * 8)
        ids = np.zeros((len(texts), pad), dtype=np.int64)
        for row, tokens in enumerate(texts):
            ids[row, :len(tokens)] = tokens
        q = torch.as_tensor(qi[np.asarray(owners)], device=self.device)
        s = torch.as_tensor(si[np.asarray(owners)], device=self.device)
        qh, qm, sh, sm = self.maps
        qvalid, svalid = qm[q], sm[s]
        if perturb:
            # The same pair, same text and numerical features, with all GIS slots masked.
            qvalid, svalid = torch.zeros_like(qvalid), torch.zeros_like(svalid)
        logits = model(torch.as_tensor(ids, device=self.device), qh[q], sh[s], qvalid, svalid, self.spatial[q, s]).float()
        if len(owners) == len(qi):
            return logits
        owner = torch.as_tensor(owners, device=self.device)
        sums = logits.new_zeros(len(qi)).index_add(0, owner, logits)
        return sums / torch.bincount(owner, minlength=len(qi))
