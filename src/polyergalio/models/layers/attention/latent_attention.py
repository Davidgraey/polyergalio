"""
Softmax attention over the low-rank latent of DeepSeek-V3's Multi-head Latent Attention (MLA).

MLA compresses each token into a smaller latent, c_KV = RMSNorm(W_DKV x), and rebuilds every head's keys and values from
it, K = W_UK c_KV and V = W_UV c_KV; queries are compressed the same way. These layers are standard scaled
dot-product attention on top of that bottleneck
The decoder only needs to keep c_KV per token.
"""

from typing import Optional

import numpy as np
from numpy.typing import NDArray

from polyergalio.models.activations import activation_dictionary, derivative_dictionary
from polyergalio.models.layers.attention.attention_heads import (
    resolve_head_dimension,
    broadcast_valid,
    LatentHead,
    merge_heads,
    split_heads,
)
from polyergalio.models.layers.basic_layers import (
    FullyConnectedLayer,
    Layer,
    PersistentMemory,
)
from polyergalio.models.layers.attention.attention_utils import check_decoding_started, check_eval_mode
from polyergalio.models.validation import check_range, check_shape


class LatentAttention(Layer):
    """
    Bidirectional multi-head attention whose keys and values come from a shared low-rank latent projection

        c_Q - First Low-Rank bottleneck for queries
        c_Q = RMSNorm(W_DQ x)

        # c_KV - our second Low-Rank bottleneck for keys and valuse (SHARED latent space for both)
        c_KV = RMSNorm(W_DKV x)

        q = W_UQ c_Q

        k = W_UK c_KV
        v = W_UV c_KV
        P = softmax1(q k^T / sqrt(d))      (softmax when softmax_one=False)

        y = P v

        out = W_O y

    query_head is a LatentHead for q. kv_head is one LatentHead with 2 * num_heads heads on the shared c_KV: the first
    num_heads outputs are the keys and the rest the values. Padded keys get zero attention weight.

    memory_tokens learned slots (PersistentMemory, as in SPECTRE) are prepended to the key/value stream: every head
    reads them through c_KV, they are never queries and never masked.

    There is no positional signal; apply positions upstream when order matters.

    block_size switches to FlashAttention-style tiling: scores are taken block by block with an online softmax, only
    the attended output and each row's logsumexp are cached, and backward recomputes each probability block. Memory
    goes from O(T^2) to O(T * block_size); blocks with no allowed pair are skipped.

    Input shape: (batch, sequence, hidden_dimension)
    Output shape: (batch, sequence, hidden_dimension)
    """

    preserves_shape = True
    causal = False
    parameter_names = ("query_head", "kv_head", "output_projection")
    cache_names = (
        "query",
        "key",
        "value",
        "probabilities",
        "attended",
        "logsumexp",
        "key_valid",
    )

    def __init__(
        self,
        hidden_dimension: int,
        num_heads: int,
        kv_rank: int,
        query_rank: Optional[int] = None,
        head_dimension: Optional[int] = None,
        memory_tokens: int = 0,
        block_size: Optional[int] = None,
        softmax_one: bool = True,
    ):
        """
        Parameters
        ----------
        hidden_dimension : channel width of the input and output
        num_heads : attention heads, each reading its own slice of the up-projected queries, keys and values
        kv_rank : width of the key/value latent c_KV
        query_rank : width of the query latent c_Q, kv_rank if None
        head_dimension : width of each head, hidden_dimension // num_heads if None
        memory_tokens : size of an optional learned, persistent key/value bank, 0 disables it
        block_size : query and key tile length for blocked attention, None for the exact full-matrix path
        softmax_one : normalise with softmax1, exp(x_i) / (1 + sum_j exp(x_j)), so a query can attend to
            nothing; False for softmax
        """
        head_dimension = resolve_head_dimension(hidden_dimension, num_heads, head_dimension)
        check_range("memory_tokens", memory_tokens, 0)
        super().__init__()
        self.hidden_dimension = hidden_dimension
        self.memory_tokens = memory_tokens
        self.block_size = block_size
        self.softmax_one = softmax_one
        activation_type = "softmax_one" if softmax_one else "softmax"
        self.activation_function = activation_dictionary[activation_type]
        self.activation_derivative = derivative_dictionary[activation_type]
        self.num_heads = num_heads
        self.kv_rank = kv_rank
        self.query_rank = query_rank or kv_rank
        self.head_dimension = head_dimension
        # keep recast
        self.scale = float(1.0 / np.sqrt(self.head_dimension))
        self.declare_shapes(
            inputs=((None, hidden_dimension),), outputs=((None, hidden_dimension),)
        )

        inner = self.num_heads * self.head_dimension
        self.query_head = LatentHead(
            self.num_heads, self.head_dimension, self.query_rank, hidden_dimension
        )
        self.kv_head = LatentHead(
            2 * self.num_heads, self.head_dimension, kv_rank, hidden_dimension
        )
        self.output_projection = FullyConnectedLayer(inner, hidden_dimension, "linear")
        if memory_tokens:
            self.memory = PersistentMemory(
                memory_tokens=memory_tokens, hidden_dimension=hidden_dimension
            )
            self.parameter_names = self.parameter_names + ("memory",)
        self.zero_gradients()

    def compress(self, input_data: NDArray) -> NDArray:
        """(..., hidden_dimension) -> (..., kv_rank), the latent c_KV that is all a cache needs to keep"""
        return self.kv_head.compress(input_data)

    def project_queries(self, input_data: NDArray) -> NDArray:
        """(..., hidden_dimension) -> (..., num_heads, head_dimension)"""
        return split_heads(self.query_head.forward(input_data), self.num_heads)

    def project_keys_values(self, input_data: NDArray) -> tuple[NDArray, NDArray]:
        """(..., hidden_dimension) -> keys and values, each (..., num_heads, head_dimension)"""
        heads = split_heads(self.kv_head.forward(input_data), 2 * self.num_heads)
        return heads[..., : self.num_heads, :], heads[..., self.num_heads :, :]

    def allowed_pairs(self, mask: NDArray, length: int) -> NDArray:
        """(batch, 1, length, length) bool, True where a query position may read a key position"""
        return np.broadcast_to(
            mask[:, None, None, :] > 0, (mask.shape[0], 1, length, length)
        )

    def block_allowed(self, key_valid: NDArray, queries: slice, keys: slice) -> NDArray:
        """(batch, 1, 1 or query block, key block) bool for one tile; key positions count memory first"""
        return key_valid[:, None, None, keys]

    def block_needed(self, queries: slice, keys: slice) -> bool:
        """False when no pair in the tile can be allowed, so the tile is skipped"""
        return True

    def forward(self, input_data: NDArray, mask: Optional[NDArray] = None) -> NDArray:
        """
        Parameters
        ----------
        input_data : (batch, sequence, hidden_dimension)
        mask : (batch, sequence), 1 for a real token and 0 for padding

        Returns
        -------
        (batch, sequence, hidden_dimension)
        """
        check_shape("input_data", input_data, (None, None, self.hidden_dimension))
        batch, length, _ = input_data.shape
        mask = np.ones((batch, length)) if mask is None else mask
        query = self.project_queries(input_data)
        key, value = self.project_keys_values(
            self.memory.prepend(input_data) if self.memory_tokens else input_data
        )
        if self.block_size:
            return self.output_projection.forward(
                merge_heads(self.blocked_forward(query, key, value, mask))
            )

        allowed = self.allowed_pairs(mask, length)
        if self.memory_tokens:
            memory_allowed = np.ones((batch, 1, length, self.memory_tokens), dtype=bool)
            allowed = np.concatenate([memory_allowed, allowed], axis=-1)
        scores = np.einsum("bthd,bshd->bhts", query, key, optimize=True) * self.scale
        probabilities = self.activation_function(scores, mask=allowed)
        if self.training:
            self.query, self.key, self.value, self.probabilities = (
                query,
                key,
                value,
                probabilities,
            )
        attended = np.einsum("bhts,bshd->bthd", probabilities, value, optimize=True)
        return self.output_projection.forward(merge_heads(attended))

    def blocked_forward(
        self, query: NDArray, key: NDArray, value: NDArray, mask: NDArray
    ) -> NDArray:
        """
        Online-softmax attention over (block_size x block_size) tiles.

        Parameters
        ----------
        query : (batch, sequence, num_heads, head_dimension)
        key, value : (batch, memory_tokens + sequence, num_heads, head_dimension)
        mask : (batch, sequence)

        Returns
        -------
        (batch, sequence, num_heads, head_dimension)
        """
        batch, length = mask.shape
        key_length = key.shape[1]
        block = self.block_size
        key_valid = np.concatenate(
            [np.ones((batch, self.memory_tokens), dtype=bool), mask > 0], axis=1
        )
        query_heads = np.ascontiguousarray(query.transpose(0, 2, 1, 3))
        key_heads_t = np.ascontiguousarray(key.transpose(0, 2, 3, 1))
        value_heads = np.ascontiguousarray(value.transpose(0, 2, 1, 3))

        attended = np.zeros_like(query_heads)
        logsumexp = np.empty(query_heads.shape[:3] + (1,), dtype=query_heads.dtype)
        for query_start in range(0, length, block):
            queries = slice(query_start, min(query_start + block, length))
            query_block = query_heads[:, :, queries] * self.scale
            start = 0.0 if self.softmax_one else -np.inf
            running_max = np.full(
                query_block.shape[:3] + (1,), start, dtype=query_block.dtype
            )
            running_sum = np.full_like(running_max, 1.0 if self.softmax_one else 0.0)
            accumulator = attended[:, :, queries]
            for key_start in range(0, key_length, block):
                keys = slice(key_start, min(key_start + block, key_length))
                if not self.block_needed(queries, keys):
                    continue
                scores = query_block @ key_heads_t[..., keys]
                allowed = self.block_allowed(key_valid, queries, keys)
                np.copyto(scores, -np.inf, where=~allowed)
                new_max = np.maximum(running_max, scores.max(axis=-1, keepdims=True))
                safe_max = np.where(np.isfinite(new_max), new_max, 0.0)
                np.subtract(scores, safe_max, out=scores)
                np.exp(scores, out=scores)
                correction = np.exp(running_max - safe_max)
                running_sum *= correction
                running_sum += scores.sum(axis=-1, keepdims=True)
                accumulator *= correction
                accumulator += scores @ value_heads[:, :, keys]
                running_max = new_max
            accumulator /= np.maximum(running_sum, 1e-30)
            safe_max = np.where(np.isfinite(running_max), running_max, 0.0)
            with np.errstate(divide="ignore"):
                logsumexp[:, :, queries] = np.where(
                    running_sum > 0, safe_max + np.log(running_sum), np.inf
                )

        if self.training:
            self.query, self.key, self.value = query_heads, key_heads_t, value_heads
            self.attended, self.logsumexp, self.key_valid = (
                attended,
                logsumexp,
                key_valid,
            )
            self.probabilities = None
        return attended.transpose(0, 2, 1, 3)

    def blocked_backward(
        self, attended_gradient: NDArray
    ) -> tuple[NDArray, NDArray, NDArray]:
        """
        Recompute each probability tile from the cached logsumexp and accumulate gradients.

        Parameters
        ----------
        attended_gradient : (batch, sequence, num_heads, head_dimension)

        Returns
        -------
        query, key and value gradients, each (batch, positions, num_heads, head_dimension)
        """
        block = self.block_size
        length = self.query.shape[2]
        key_length = self.key.shape[3]
        gradient_heads = np.ascontiguousarray(attended_gradient.transpose(0, 2, 1, 3))
        delta = (gradient_heads * self.attended).sum(axis=-1, keepdims=True)
        query_gradient = np.zeros_like(self.query)
        key_gradient_t = np.zeros_like(self.key)
        value_gradient = np.zeros_like(self.value)
        for query_start in range(0, length, block):
            queries = slice(query_start, min(query_start + block, length))
            query_block = self.query[:, :, queries] * self.scale
            gradient_block = gradient_heads[:, :, queries]
            for key_start in range(0, key_length, block):
                keys = slice(key_start, min(key_start + block, key_length))
                if not self.block_needed(queries, keys):
                    continue
                probabilities = query_block @ self.key[..., keys]
                np.subtract(
                    probabilities, self.logsumexp[:, :, queries], out=probabilities
                )
                np.exp(probabilities, out=probabilities)
                np.copyto(
                    probabilities,
                    0.0,
                    where=~self.block_allowed(self.key_valid, queries, keys),
                )
                value_gradient[:, :, keys] += (
                    probabilities.swapaxes(-1, -2) @ gradient_block
                )
                score_gradient = gradient_block @ self.value[:, :, keys].swapaxes(
                    -1, -2
                )
                score_gradient -= delta[:, :, queries]
                score_gradient *= probabilities
                score_gradient *= self.scale
                query_gradient[:, :, queries] += score_gradient @ self.key[
                    ..., keys
                ].swapaxes(-1, -2)
                key_gradient_t[..., keys] += (
                    self.query[:, :, queries].swapaxes(-1, -2) @ score_gradient
                )
        return (
            query_gradient.transpose(0, 2, 1, 3),
            key_gradient_t.transpose(0, 3, 1, 2),
            value_gradient.transpose(0, 2, 1, 3),
        )

    def backward(self, incoming_gradient: NDArray) -> NDArray:
        attended_gradient = split_heads(
            self.output_projection.backward(incoming_gradient), self.num_heads
        )
        if self.block_size:
            query_gradient, key_gradient, value_gradient = self.blocked_backward(
                attended_gradient
            )
        else:
            query_gradient, key_gradient, value_gradient = self.exact_backward(
                attended_gradient
            )

        kv_gradient = np.concatenate(
            [merge_heads(key_gradient), merge_heads(value_gradient)], axis=-1
        )
        kv_input_gradient = self.kv_head.backward(kv_gradient)
        if self.memory_tokens:
            kv_input_gradient = self.memory.split_gradient(kv_input_gradient)
        return self.query_head.backward(merge_heads(query_gradient)) + kv_input_gradient

    def exact_backward(
        self, attended_gradient: NDArray
    ) -> tuple[NDArray, NDArray, NDArray]:
        """query, key and value gradients from the cached full probability matrix"""
        probability_gradient = np.einsum(
            "bthd,bshd->bhts", attended_gradient, self.value, optimize=True
        )
        value_gradient = np.einsum(
            "bhts,bthd->bshd", self.probabilities, attended_gradient, optimize=True
        )
        score_gradient = self.scale * self.activation_derivative(self.probabilities, None, probability_gradient)
        query_gradient = np.einsum(
            "bhts,bshd->bthd", score_gradient, self.key, optimize=True
        )
        key_gradient = np.einsum(
            "bhts,bthd->bshd", score_gradient, self.query, optimize=True
        )
        return query_gradient, key_gradient, value_gradient

    def __str__(self):
        return (
            f"{self.__class__.__name__}, hidden {self.hidden_dimension}, {self.num_heads} heads of {self.head_dimension}, "
            f"kv rank {self.kv_rank}, query rank {self.query_rank}"
            + (f", {self.memory_tokens} memory slots" if self.memory_tokens else "")
            + (f", blocks of {self.block_size}" if self.block_size else "")
        )

    def __repr__(self):
        return self.__str__()


class LatentDecoderAttention(LatentAttention):
    """
    Causal companion to LatentAttention: position t reads only keys and values at positions <= t.

    Decoding caches the latent c_KV, kv_rank numbers per token instead of 2 * num_heads * head_dimension. Reading it
    uses MLA's absorption: q . (c W_UK + b) = (q W_UK^T) . c + q . b, so scores are taken against the cached latents
    directly. The weighted latent is expanded once through W_UV, and the value bias is scaled by the sum of the
    weights, which is below one with softmax1.

    Usage
    -----
        out = layer.forward(batch_x, mask=batch_mask)
        layer.backward(delta_out)

        layer.eval()
        last_hidden = layer.prefill(prompt_embeddings)
        for _ in range(n_new_tokens):
            last_hidden = layer.decode_step(next_token_embedding)
    """

    causal = True
    cache_names = ("latent_cache", "valid_cache")

    def allowed_pairs(self, mask: NDArray, length: int) -> NDArray:
        return super().allowed_pairs(mask, length) & np.tril(
            np.ones((length, length), dtype=bool)
        )

    def block_allowed(self, key_valid: NDArray, queries: slice, keys: slice) -> NDArray:
        query_positions = (
            np.arange(queries.start, queries.stop)[:, None] + self.memory_tokens
        )
        key_positions = np.arange(keys.start, keys.stop)[None, :]
        causal = (key_positions <= query_positions) | (
            key_positions < self.memory_tokens
        )
        return super().block_allowed(key_valid, queries, keys) & causal

    def block_needed(self, queries: slice, keys: slice) -> bool:
        return (
            keys.start < self.memory_tokens
            or keys.start <= queries.stop - 1 + self.memory_tokens
        )

    def reset_state(self, batch_size: int) -> None:
        """Start a latent cache for batch_size sequences, holding only the memory latents (if any)."""
        self.latent_cache = np.zeros(
            (batch_size, 0, self.kv_rank), dtype=self.kv_head.weights.dtype
        )
        self.valid_cache = np.zeros((batch_size, 0), dtype=bool)
        if self.memory_tokens:
            memory_latents = self.compress(self.memory.get_memory())
            self.append_latents(
                np.broadcast_to(
                    memory_latents[None], (batch_size,) + memory_latents.shape
                ),
                np.ones((batch_size, self.memory_tokens), dtype=bool),
            )

    def append_latents(self, latents: NDArray, valid: NDArray) -> None:
        self.latent_cache = np.concatenate([self.latent_cache, latents], axis=1)
        self.valid_cache = np.concatenate([self.valid_cache, valid], axis=1)

    def read_cache(self, query: NDArray) -> NDArray:
        """
        Parameters
        ----------
        query : (batch, steps, num_heads, head_dimension) projected queries of the newest steps in the cache

        Returns
        -------
        (batch, steps, hidden_dimension), each step reading the cache up to and including itself
        """
        key_weights = self.kv_head.weights[: self.num_heads]
        key_bias = self.kv_head.bias[: self.num_heads]
        value_weights = self.kv_head.weights[self.num_heads :]
        value_bias = self.kv_head.bias[self.num_heads :]

        steps, cached = query.shape[1], self.latent_cache.shape[1]
        absorbed = np.einsum("bkhd,hrd->bkhr", query, key_weights, optimize=True)
        scores = np.einsum("bkhr,bsr->bkhs", absorbed, self.latent_cache, optimize=True)
        scores = (scores + (query * key_bias).sum(axis=-1)[..., None]) * self.scale
        visible = np.arange(cached)[None, :] <= np.arange(cached - steps, cached)[:, None]
        allowed = self.valid_cache[:, None, None, :] & visible[None, :, None, :]
        weights = self.activation_function(scores, mask=allowed)
        context = np.einsum("bkhs,bsr->bkhr", weights, self.latent_cache, optimize=True)
        attended = np.einsum("bkhr,hrd->bkhd", context, value_weights, optimize=True)
        attended = attended + weights.sum(axis=-1)[..., None] * value_bias
        return self.output_projection.forward(merge_heads(attended))

    def prefill(self, input_data: NDArray, mask: Optional[NDArray] = None) -> NDArray:
        """
        Cache a prompt's latents and return the last prompt position's output.

        Parameters
        ----------
        input_data : (batch, length, hidden_dimension)
        mask : (batch, length), 1 for a real token and 0 for padding

        Returns
        -------
        (batch, hidden_dimension)
        """
        check_eval_mode(self)
        check_shape("input_data", input_data, (None, None, self.hidden_dimension))
        batch, length, _ = input_data.shape
        self.reset_state(batch)
        valid = np.ones((batch, length), dtype=bool) if mask is None else mask > 0
        self.append_latents(self.compress(input_data), valid)
        return self.read_cache(self.project_queries(input_data[:, -1:]))[:, 0]

    def decode_step(self, input_t: NDArray, valid=True) -> NDArray:
        """
        Cache one token's latent and return its output.

        Parameters
        ----------
        input_t : (batch, hidden_dimension) embedding of the new token
        valid : bool or (batch,) bools; False marks a padding step that later tokens cannot read

        Returns
        -------
        (batch, hidden_dimension)
        """
        check_eval_mode(self)
        check_decoding_started(self.latent_cache)
        check_shape("input_t", input_t, (None, self.hidden_dimension))
        step_valid = np.broadcast_to(
            np.asarray(valid, dtype=bool), (input_t.shape[0],)
        )[:, None]
        self.append_latents(self.compress(input_t)[:, None], step_valid)
        return self.read_cache(self.project_queries(input_t[:, None]))[:, 0]

    def decode_steps(self, input_data: NDArray, valid=True) -> NDArray:
        """
        Parameters
        ----------
        input_data : (batch, steps, hidden_dimension) new tokens, oldest first
        valid : bool, (batch,) or (batch, steps) bools; False marks a padding step that later tokens cannot read

        Returns
        -------
        (batch, steps, hidden_dimension), each step reading everything before it and itself
        """
        check_eval_mode(self)
        check_decoding_started(self.latent_cache)
        batch, steps, _ = input_data.shape
        self.append_latents(self.compress(input_data), broadcast_valid(valid, batch, steps))
        return self.read_cache(self.project_queries(input_data))

    def rewind(self, num_steps: int) -> None:
        """Forget the last num_steps decoded tokens."""
        kept = self.latent_cache.shape[1] - num_steps
        self.latent_cache, self.valid_cache = self.latent_cache[:, :kept], self.valid_cache[:, :kept]

    def get_decode_state(self) -> dict:
        return {"latent_cache": self.latent_cache, "valid_cache": self.valid_cache}

    def set_decode_state(self, state: dict) -> None:
        self.latent_cache, self.valid_cache = state["latent_cache"], state["valid_cache"]

    def __str__(self):
        return f"{super().__str__()}, causal"
