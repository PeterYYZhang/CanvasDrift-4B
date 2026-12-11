"""Circular image attention with globally visible text and tiled token order."""

from collections import OrderedDict
from contextlib import contextmanager

import torch
import torch.nn.functional as F
from torch.nn.attention.flex_attention import BlockMask, flex_attention
from torch.overrides import TorchFunctionMode


def image_permutation(height, width, tile_size, device):
    tile_height, tile_width = tile_size
    index = torch.arange(height * width, device=device)
    row, column = index // width, index % width
    key = (
        ((row // tile_height) * ((width + tile_width - 1) // tile_width) + column // tile_width)
        * (tile_height * tile_width)
        + (row % tile_height) * tile_width
        + column % tile_width
    )
    return torch.argsort(key)


def mask_function(height, width, text_tokens, radius, order):
    total = text_tokens + height * width

    def allowed(batch, head, query, key):
        qi = order[(query - text_tokens).clamp(0, height * width - 1)]
        ki = order[(key - text_tokens).clamp(0, height * width - 1)]
        row_distance = qi // width - ki // width
        column_distance = qi % width - ki % width
        nearby = row_distance.square() + column_distance.square() < radius * radius
        return (query < total) & (key < total) & ((query < text_tokens) | (key < text_tokens) | nearby)

    return allowed


def build_block_mask(height, width, text_tokens, radius, block_size, order):
    total = text_tokens + height * width
    device = order.device
    start = torch.arange(0, total, block_size, device=device)
    end = (start + block_size).clamp_max(total)
    index = start[:, None] + torch.arange(block_size, device=device)[None, :]
    valid = (index >= text_tokens) & (index < total)
    physical = order[(index - text_tokens).clamp(0, height * width - 1)]
    rows, columns = physical // width, physical % width
    r0 = torch.where(valid, rows, height).amin(-1)
    r1 = torch.where(valid, rows, -1).amax(-1)
    c0 = torch.where(valid, columns, width).amin(-1)
    c1 = torch.where(valid, columns, -1).amax(-1)
    dr = torch.maximum(r0[:, None] - r1[None, :], r0[None, :] - r1[:, None]).clamp_min(0)
    dc = torch.maximum(c0[:, None] - c1[None, :], c0[None, :] - c1[:, None]).clamp_min(0)
    maxdr = torch.maximum((r0[:, None] - r1[None, :]).abs(), (r1[:, None] - r0[None, :]).abs())
    maxdc = torch.maximum((c0[:, None] - c1[None, :]).abs(), (c1[:, None] - c0[None, :]).abs())
    near = (dr.square() + dc.square())[None] < radius * radius
    all_near = (maxdr.square() + maxdc.square())[None] < radius * radius
    has_text, only_text = start < text_tokens, end <= text_tokens
    possible = has_text[None, :, None] | has_text[None, None, :] | near
    full = only_text[None, :, None] | only_text[None, None, :] | all_near
    complete = start + block_size <= total
    full = full & complete[None, :, None] & complete[None, None, :] & possible

    def indices(support):
        return (
            support.sum(-1, dtype=torch.int32)[:, None].contiguous(),
            torch.argsort(support.int(), dim=-1, descending=True, stable=True)[:, None].int().contiguous(),
        )

    counts, index = indices(possible & ~full)
    full_counts, full_index = indices(full)
    return BlockMask.from_kv_blocks(
        counts,
        index,
        full_counts,
        full_index,
        BLOCK_SIZE=block_size,
        mask_mod=mask_function(height, width, text_tokens, radius, order),
        seq_lengths=(total, total),
    )


class LocalAttention:
    def __init__(self, cfg):
        self.cfg = cfg
        self.cache = OrderedDict()
        self.orders = OrderedDict()
        self.compiled = None
        self.calls = 0

    def permutation(self, height, width, device):
        key = height, width, tuple(self.cfg.tile_size), str(device)
        if key not in self.orders:
            order = image_permutation(height, width, self.cfg.tile_size, device)
            self.orders[key] = order, torch.argsort(order)
            if len(self.orders) > self.cfg.cache_size:
                self.orders.popitem(last=False)
        self.orders.move_to_end(key)
        return self.orders[key]

    def __call__(self, query, key, value, height, width, text_tokens):
        total = text_tokens + height * width
        if query.shape != key.shape or query.shape != value.shape or query.shape[-2] != total:
            raise ValueError("Local attention requires aligned text and image tokens")
        self.calls += 1
        order, _ = self.permutation(height, width, query.device)
        if query.device.type == "cpu":
            if total > 4096:
                raise ValueError("CPU attention is limited to small model checks")
            coordinates = torch.arange(total, device=query.device)
            allowed = mask_function(height, width, text_tokens, self.cfg.radius, order)
            mask = allowed(0, 0, coordinates[:, None], coordinates[None, :])[None, None]
            return F.scaled_dot_product_attention(query, key, value, attn_mask=mask)
        cache_key = (
            height,
            width,
            text_tokens,
            self.cfg.radius,
            self.cfg.block_size,
            tuple(self.cfg.tile_size),
            str(query.device),
        )
        if cache_key not in self.cache:
            self.cache[cache_key] = build_block_mask(
                height, width, text_tokens, self.cfg.radius, self.cfg.block_size, order
            )
            if len(self.cache) > self.cfg.cache_size:
                self.cache.popitem(last=False)
        self.cache.move_to_end(cache_key)
        if self.compiled is None:
            self.compiled = torch.compile(flex_attention, dynamic=False)
        return self.compiled(query, key, value, block_mask=self.cache[cache_key])

    @contextmanager
    def scope(self, height, width, text_tokens):
        with LocalAttentionMode(self, (height, width, text_tokens)):
            yield


class LocalAttentionMode(TorchFunctionMode):
    def __init__(self, attention, layout):
        self.attention = attention
        self.layout = layout

    def __torch_function__(self, func, types, args=(), kwargs=None):
        kwargs = kwargs or {}
        if func is F.scaled_dot_product_attention:
            query, key, value = args[:3]
            # The upstream text-to-image forward includes an empty reference branch.
            if query.shape[-2] == 0:
                return torch.empty_like(query)
            if (len(args) > 3 and args[3] is not None) or kwargs.get("attn_mask") is not None:
                raise ValueError("An external mask cannot be combined with local attention")
            return self.attention(query, key, value, *self.layout)
        return func(*args, **kwargs)
