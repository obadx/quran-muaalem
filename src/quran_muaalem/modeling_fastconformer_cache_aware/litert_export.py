"""Small helpers for exporting the FastConformer to LiteRT.

The only non-trivial piece is :class:`MelSpectrogramExportWrapper`, which
rewrites NeMo's STFT-based mel front-end with LiteRT-friendly operations.
It reuses the live NeMo buffers, so its output matches NeMo.

Also provides :func:`prepare_encoder_for_export` and a tiny interpreter
wrapper used by the export script and parity tests.
"""

from __future__ import annotations

import types
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Union

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .modeling_fastconformer_cache_aware_ctc import (
    FastConformerCache,
    FastConformerCacheAwareMultilevelCTC,
)
from .processor import StreamingProcessorMath

ProcessorOutput = Sequence[np.ndarray]
ProcessorCallable = Callable[[np.ndarray, np.ndarray], ProcessorOutput]
ModelRunner = Callable[
    [np.ndarray, np.ndarray, np.ndarray, np.ndarray], ProcessorOutput
]
CacheArrays = tuple[np.ndarray, np.ndarray, np.ndarray]


# ---------------------------------------------------------------------------
# Mel-spectrogram export wrapper
# ---------------------------------------------------------------------------


class MelSpectrogramExportWrapper(nn.Module):
    """TFLite-friendly re-implementation of NeMo's mel preprocessor.

    Mirrors ``nemo.collections.asr.modules.AudioToMelSpectrogramPreprocessor``
    (its :class:`FilterbankFeatures` featurizer) in **evaluation mode**
    with export-safe operators only:

    1.  pre-emphasis (``preemph`` coefficient from the NeMo module),
    2.  reflect padding of ``n_fft // 2`` samples on both sides (the
        ``center=True`` behaviour of ``torch.stft``),
    3.  frame extraction via an identity ``conv1d`` kernel with stride
        ``hop_length`` (equivalent to ``unfold`` but guaranteed to lower
        to TFLite ``CONV_2D``),
    4.  hann windowing (the NeMo window buffer, zero-padded to ``n_fft``
        exactly like ``torch.stft`` pads ``win_length < n_fft``),
    5.  one-sided real FFT via ``torch.fft.rfft``.  LiteRT lowers this to
        ``RFFT2D`` + ``COMPLEX_ABS``; writing ``abs(rfft(...))`` avoids the
        complex tensors that make direct ``torch.stft`` conversion fail,
    6.  magnitude → ``mag_power`` (power spectrum) → mel filterbank
        (the NeMo ``fb`` buffer) → log with the module's zero guard,
    7.  zeroing of frames beyond the valid length (NeMo's ``pad_value``
        masking).

    Dither is intentionally absent so the exported processor is
    deterministic. The parity test disables NeMo's dither for the same
    reason.

    Args:
        nemo_preprocessor:
            The NeMo ``AudioToMelSpectrogramPreprocessor`` (or the
            :class:`~processor.FastConformerMelProcessor` wrapper holding
            one via ``._processor``) whose buffers and settings are
            replicated.

    Raises:
        NotImplementedError:
            If the source module uses a configuration this wrapper does
            not mirror (``exact_pad=True``, ``stft_pad_amount``,
            ``frame_splicing > 1``, ``normalize != "NA"``, or a
            string-typed log zero guard).
    """

    def __init__(
        self,
        nemo_preprocessor: nn.Module,
    ) -> None:
        super().__init__()
        from nemo.collections.asr.modules.audio_preprocessing import (
            FilterbankFeatures,
        )

        # Accept either the NeMo module itself or the FastConformerMelProcessor
        # wrapper holding it under ``._processor`` (which is not an nn.Module).
        module = getattr(nemo_preprocessor, "_processor", nemo_preprocessor)
        if not isinstance(module, nn.Module):
            raise TypeError(
                "nemo_preprocessor must be a NeMo AudioToMelSpectrogramPreprocessor "
                "or a FastConformerMelProcessor; got "
                f"{type(nemo_preprocessor).__name__}."
            )
        feat: FilterbankFeatures | None = next(
            (m for m in module.modules() if isinstance(m, FilterbankFeatures)),
            None,
        )
        if feat is None:
            raise TypeError(
                "nemo_preprocessor must contain a FilterbankFeatures module "
                "(expected nemo AudioToMelSpectrogramPreprocessor or "
                "FastConformerMelProcessor)."
            )

        # --- STFT parameters -------------------------------------------
        self.n_fft = int(feat.n_fft)
        self.hop_length = int(feat.hop_length)
        self.win_length = int(feat.win_length)

        if feat.stft_pad_amount is not None:
            raise NotImplementedError(
                "exact_pad / stft_pad_amount is not mirrored by this wrapper; "
                "the exported config uses center=True padding."
            )

        # --- pre-emphasis ----------------------------------------------
        self.preemph = None if feat.preemph is None else float(feat.preemph)

        # --- window buffer, zero-padded to n_fft like torch.stft ---------
        # torch.stft pads the window to n_fft, centred:
        # left = (n_fft - win_length) // 2, right = the remainder.
        win = feat.window.detach().to(torch.float32).reshape(-1)
        left = (self.n_fft - self.win_length) // 2
        right = self.n_fft - self.win_length - left
        self.register_buffer(
            "window_padded", F.pad(win, (left, right), mode="constant", value=0.0)
        )

        # --- framing kernel: identity conv ------------------------------
        # conv1d(x, eye(n_fft).reshape(n_fft, 1, n_fft), stride=hop) copies
        # each n_fft-sample frame to one output channel; equivalent to
        # x.unfold(-1, n_fft, hop) but lowers to TFLite CONV_2D.
        eye = torch.eye(self.n_fft, dtype=torch.float32)
        self.register_buffer("frame_kernel", eye.reshape(self.n_fft, 1, self.n_fft))

        # --- mel filterbank -----------------------------------------------
        self.register_buffer("fb", feat.fb.detach().to(torch.float32))

        # --- log / power / masking settings ------------------------------
        self.mag_power = float(feat.mag_power)
        self.log = bool(feat.log)
        self.log_zero_guard_type = feat.log_zero_guard_type
        guard_value = feat.log_zero_guard_value
        if not isinstance(guard_value, (int, float)):
            raise NotImplementedError(
                f"String-typed log_zero_guard_value ({guard_value!r}) is not "
                "mirrored by this wrapper."
            )
        self.log_zero_guard_value = float(guard_value)
        self.pad_value = float(feat.pad_value)

        if int(getattr(feat, "frame_splicing", 1)) != 1:
            raise NotImplementedError("frame_splicing > 1 is not mirrored.")
        if feat.normalize != "NA":
            raise NotImplementedError(
                f"normalize={feat.normalize!r} is not mirrored (expected 'NA')."
            )

    # -- properties ------------------------------------------------------

    @property
    def num_frames(self) -> int:
        """Frames produced for a fully valid input (center=True formula)."""
        return 1 + 2 * (self.n_fft // 2) // self.hop_length

    def get_seq_len(self, length: torch.Tensor) -> torch.Tensor:
        """NeMo's ``FilterbankFeatures.get_seq_len`` (center=True path).

        ``pad_amount = n_fft // 2 * 2 = n_fft`` for centre padding, so::

            seq_len = floor((seq_len + n_fft - n_fft) / hop) + 1
                    = floor(seq_len / hop) + 1
        """
        return torch.div(length, self.hop_length, rounding_mode="floor") + 1

    # -- forward -----------------------------------------------------------

    def forward(
        self,
        input_signal: torch.Tensor,
        length: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute log-mel spectrograms.

        Args:
            input_signal:
                Raw PCM waveforms, shape ``(batch_size, num_samples)``.
            length:
                Valid sample counts, shape ``(batch_size,)``.  Use **int32**
                for LiteRT exports (int64 model I/O is downcast).
            Returns:
                ``(mel, mel_len)`` — log-mel spectrograms of shape
                ``(batch_size, num_mel_bins, num_frames)`` and valid frame
                counts of the input dtype.
        """
        x = input_signal

        # 1. pre-emphasis (NeMo: keep the first sample untouched).
        if self.preemph is not None:
            x = torch.cat((x[:, :1], x[:, 1:] - self.preemph * x[:, :-1]), dim=1)

        # 2. centre padding (torch.stft center=True, reflect mode).
        pad = self.n_fft // 2
        x = F.pad(x.unsqueeze(1), (pad, pad), mode="reflect").squeeze(1)

        # 3. framing via identity conv: (B, 1, L') -> (B, n_fft, T).
        frames = F.conv1d(x.unsqueeze(1), self.frame_kernel, stride=self.hop_length)
        frames = frames.transpose(1, 2)  # (B, T, n_fft)

        # 4. windowing.
        frames = frames * self.window_padded

        # 5. one-sided real FFT.  ``abs`` keeps the exported graph free of
        #    complex tensors (LiteRT lowers this to RFFT2D + COMPLEX_ABS).
        spec = torch.abs(torch.fft.rfft(frames, n=self.n_fft, dim=-1))

        # 6. power spectrum → mel filterbank → log.
        #    NeMo's torch.stft returns (B, bins, T) and matmuls fb (1, 80, 257)
        #    against it; transpose our (B, T, bins) layout to match.
        if self.mag_power != 1.0:
            spec = spec.pow(self.mag_power)
        mel = torch.matmul(self.fb, spec.transpose(1, 2))  # (B, num_mel, T)
        if self.log:
            if self.log_zero_guard_type == "add":
                mel = torch.log(mel + self.log_zero_guard_value)
            elif self.log_zero_guard_type == "clamp":
                mel = torch.log(torch.clamp(mel, min=self.log_zero_guard_value))
            else:
                raise ValueError(
                    f"Unknown log_zero_guard_type: {self.log_zero_guard_type!r}"
                )

        # 7. zero out frames beyond the valid length.
        mel_len = self.get_seq_len(length)
        num_frames = mel.size(-1)
        pos = torch.arange(num_frames, device=mel.device).unsqueeze(0)
        mask = pos >= mel_len.to(torch.int64).unsqueeze(-1)  # (B, T)
        mel = torch.where(
            mask.unsqueeze(1),
            torch.full_like(mel, self.pad_value),
            mel,
        )
        return mel, mel_len

    # -- parity helper -----------------------------------------------------

    @torch.no_grad()
    def verify_against_nemo(
        self,
        nemo_preprocessor: nn.Module,
        audio: torch.Tensor,
        length: torch.Tensor,
    ) -> tuple[float, bool]:
        """Compare this wrapper against the NeMo preprocessor in torch.

        Args:
            nemo_preprocessor:
                The NeMo ``AudioToMelSpectrogramPreprocessor`` (or a
                :class:`~processor.FastConformerMelProcessor` — anything
                callable as ``(input_signal=..., length=...)``).
            audio:
                Raw waveform batch, shape ``(batch_size, num_samples)``.
            length:
                Valid sample counts, shape ``(batch_size,)``.

        Returns:
            ``(max_abs_diff, lengths_equal)`` — the maximum absolute
            difference between the two log-mel outputs and whether the
            returned frame lengths match exactly.
        """
        ref_mel, ref_len = nemo_preprocessor(input_signal=audio, length=length)
        mel, mel_len = self.forward(audio, length)
        max_abs_diff = float((mel - ref_mel).abs().max())
        lengths_equal = bool(
            torch.equal(mel_len.to(torch.int64), ref_len.to(torch.int64))
        )
        return max_abs_diff, lengths_equal


# ---------------------------------------------------------------------------
# Encoder export preparation
# ---------------------------------------------------------------------------


def prepare_encoder_for_export(
    model,
    max_encoder_frames: int = 1024,
) -> None:
    """Prepare the encoder for ``torch.export``.

    This does two things:

    1.  Build the relative-position table for ``max_encoder_frames`` and
        replace ``_ensure_pos_enc_pe`` with a no-op.  The original method
        uses a data-dependent Python ``bool``, which ``torch.export``
        cannot trace.
    2.  Disable ``fp32_pre_encode``.  It is only relevant under autocast
        (not used during export), and disabling it keeps the subsampling
        tensors under their own ``pre_encode`` scope so the quantizer can
        leave them in float32.
    """
    encoder = model.encoder
    encoder.fp32_pre_encode = False
    encoder._ensure_pos_enc_pe(max_encoder_frames, torch.device("cpu"), torch.float32)
    encoder._ensure_pos_enc_pe = types.MethodType(
        lambda self, *args, **kwargs: None, encoder
    )


# ---------------------------------------------------------------------------
# Streaming export and chunking
# ---------------------------------------------------------------------------


def _pair(value) -> tuple[int, int]:
    if isinstance(value, (list, tuple)):
        return int(value[0]), int(value[1])
    return int(value), int(value)


@dataclass(frozen=True)
class StreamingGeometry:
    """Fixed sizes used by the exported streaming graph."""

    features: int
    hop: int
    first_frames: int
    chunk_frames: int
    overlap_frames: int
    model_frames: int
    warmup_frames: int
    encoder_frames: int
    processor_chunk: int
    processor_front_pad: int
    processor_overlap: int
    processor_drop_start: int
    processor_drop_end: int
    processor_frames: int
    processor_samples: int
    last_channel_cache_size: int

    @classmethod
    def from_model(
        cls, model: FastConformerCacheAwareMultilevelCTC
    ) -> "StreamingGeometry":
        cfg = model.encoder.streaming_cfg
        first_frames, chunk_frames = _pair(cfg.chunk_size)
        _, overlap_frames = _pair(cfg.pre_encode_cache_size)

        processor = model.config.processor_kwargs
        hop = int(round(processor["window_stride"] * processor["sample_rate"]))
        n_fft = int(processor["n_fft"])
        window = int(round(processor["window_size"] * processor["sample_rate"]))

        sp = StreamingProcessorMath()
        assert sp.hop == hop, (sp.hop, hop)
        assert sp.n_fft == n_fft, (sp.n_fft, n_fft)
        assert sp.window == window, (sp.window, window)

        # Pick the processor chunk whose middle output is exactly the model's
        # 52-frame stride.  The test math then advances by 8320 samples.
        processor_frames_for_model = chunk_frames - 2
        processor_chunk = sp.calc_chunk_from_frames(processor_frames_for_model)
        processor_samples = processor_chunk + sp.front_pad
        processor_frames = sp.calc_samples_to_frames(processor_samples)
        kept_middle = processor_frames - sp.drop_start - sp.drop_end
        assert kept_middle == chunk_frames, (
            f"processor keeps {kept_middle} frames, model expects {chunk_frames}"
        )

        model_frames = chunk_frames + overlap_frames
        return cls(
            features=int(model.config.feat_in),
            hop=hop,
            first_frames=first_frames,
            chunk_frames=chunk_frames,
            overlap_frames=overlap_frames,
            model_frames=model_frames,
            warmup_frames=model_frames - first_frames,
            encoder_frames=int(cfg.valid_out_len),
            processor_chunk=processor_chunk,
            processor_front_pad=sp.front_pad,
            processor_overlap=sp.overlap,
            processor_drop_start=sp.drop_start,
            processor_drop_end=sp.drop_end,
            processor_frames=processor_frames,
            processor_samples=processor_samples,
            last_channel_cache_size=int(cfg.last_channel_cache_size),
        )


class StreamingASRWrapper(nn.Module):
    """Mel features and caches in, per-level logits and new caches out."""

    def __init__(self, model: FastConformerCacheAwareMultilevelCTC) -> None:
        super().__init__()
        self.model = model
        self.levels = list(model.level_to_lm_head)

    def forward(
        self,
        mel: torch.Tensor,
        cache_ch: torch.Tensor,
        cache_t: torch.Tensor,
        cache_len: torch.Tensor,
    ) -> tuple[torch.Tensor, ...]:
        length = torch.full(
            (mel.shape[0],), mel.shape[-1], dtype=torch.int64, device=mel.device
        )
        out = self.model(
            processed_signal=mel,
            processed_length=length,
            cache=FastConformerCache(
                last_channel=cache_ch,
                last_time=cache_t,
                last_channel_len=cache_len.to(torch.int64),
            ),
            keep_all_outputs=False,
            drop_extra_pre_encoded=None,
            return_dict=True,
        )
        logits = [out.logits[level] for level in self.levels]
        return (
            *logits,
            out.encoder_lengths.to(torch.int32),
            out.cache.last_channel,
            out.cache.last_time,
            out.cache.last_channel_len.to(torch.int32),
        )


def initial_cache_tensors(
    model: FastConformerCacheAwareMultilevelCTC,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Create zero cache tensors for the exported model."""
    cache_ch, cache_t, cache_len = model.encoder.get_initial_cache_state(batch_size=1)
    return cache_ch, cache_t, cache_len.to(torch.int32)


def initial_cache_arrays(
    model: FastConformerCacheAwareMultilevelCTC,
) -> CacheArrays:
    """Create zero cache arrays for the LiteRT runtime."""
    cache_ch, cache_t, cache_len = initial_cache_tensors(model)
    return (
        np.zeros(cache_ch.shape, dtype=np.float32),
        np.zeros(cache_t.shape, dtype=np.float32),
        np.zeros(cache_len.shape, dtype=np.int32),
    )


def make_streaming_mel(
    wav: np.ndarray,
    processor: ProcessorCallable,
    geo: StreamingGeometry,
) -> np.ndarray:
    """Run the processor chunk-by-chunk and return the mel stream."""
    chunk = geo.processor_chunk
    overlap = geo.processor_overlap
    num_iter = max(1, (len(wav) - chunk) // (chunk - overlap) + 2)
    total_frames = (len(wav) + geo.processor_front_pad) // geo.hop + 1

    parts = []
    for step in range(num_iter):
        start = step * (chunk - overlap)
        segment = wav[start : start + chunk]
        if len(segment) < chunk:
            segment = np.pad(segment, (0, chunk - len(segment)))

        audio = np.pad(segment, (geo.processor_front_pad, 0))
        mel, _ = processor(audio[None, :], np.array([len(audio)], dtype=np.int32))
        mel = mel[0]

        if step == 0:
            keep = mel[:, : -geo.processor_drop_end]
        elif step == num_iter - 1:
            keep = mel[:, geo.processor_drop_start :]
        else:
            keep = mel[
                :,
                geo.processor_drop_start : -geo.processor_drop_end,
            ]
        parts.append(keep)

    mel = np.concatenate(parts, axis=1)
    return mel[:, :total_frames]


def make_mel_chunks(
    wav: np.ndarray,
    processor: ProcessorCallable,
    geo: StreamingGeometry,
    mel: np.ndarray | None = None,
) -> list[np.ndarray]:
    """Return 57-frame mel chunks for the streaming model."""
    if mel is None:
        mel = make_streaming_mel(wav, processor, geo)
    chunks = []

    first = mel[:, : geo.first_frames]
    first = np.pad(first, ((0, 0), (0, geo.first_frames - first.shape[1])))
    chunks.append(np.pad(first, ((0, 0), (geo.warmup_frames, 0))))

    total_frames = mel.shape[1]
    step = 1
    while True:
        start_frame = (
            geo.first_frames - geo.overlap_frames + geo.chunk_frames * (step - 1)
        )
        if start_frame >= total_frames:
            break

        chunk = mel[:, start_frame : start_frame + geo.model_frames]
        if chunk.shape[1] < geo.model_frames:
            chunk = np.pad(chunk, ((0, 0), (0, geo.model_frames - chunk.shape[1])))
        chunks.append(chunk)
        step += 1

    return chunks


def run_streaming(
    chunks: list[np.ndarray],
    model_runner: ModelRunner,
    init_caches: CacheArrays,
    levels: Sequence[str],
) -> tuple[list[np.ndarray], int]:
    """Run all chunks through the model and concatenate the logits.

    Supports both the original 3-cache / 11-head contract and optimized
    pruned (1-head) or true KV-cache (4-cache) models. Uses zero-copy arena
    cache ping-pong automatically when ``model_runner`` is a ``LiteRTCallable``.
    """
    if isinstance(model_runner, LiteRTCallable):
        return model_runner.run_streaming_arena(chunks, init_caches, len(levels))

    caches = tuple(init_caches)
    n_levels = len(levels)
    per_level = [[] for _ in range(n_levels)]
    encoder_len = 0

    for chunk in chunks:
        outputs = model_runner(chunk[None, :, :], *caches)
        for index in range(n_levels):
            per_level[index].append(outputs[index][0])
        encoder_len = int(outputs[n_levels][0])
        caches = tuple(outputs[n_levels + 1 :])

    logits = [np.concatenate(parts, axis=0) for parts in per_level]
    return logits, encoder_len


# ---------------------------------------------------------------------------
# LiteRT flatbuffer inspection
# ---------------------------------------------------------------------------


def list_tflite_tensors(tflite_path: Union[str, Path]) -> list[dict]:
    """List all tensors of a .tflite flatbuffer.

    Uses the flatbuffer reader shipped with ``ai_edge_quantizer`` so no
    extra dependency is needed.

    Args:
        tflite_path:
            Path to a ``.tflite`` file.

    Returns:
        List of ``{"name": str, "type": str}`` dicts, one per tensor in
        subgraph order.
    """
    from ai_edge_quantizer.utils import tfl_flatbuffer_utils as fbu

    flatbuffer = fbu.read_model(Path(tflite_path))
    subgraph = flatbuffer.subgraphs[0]
    tensors = []
    for tensor in subgraph.tensors:
        tensors.append(
            {
                "name": fbu.get_tensor_name(tensor),
                "type": fbu.TENSOR_CODE_TO_TYPE[tensor.type],
            }
        )
    return tensors


# ---------------------------------------------------------------------------
# LiteRT runtime helper
# ---------------------------------------------------------------------------


class LiteRTCallable:
    """Minimal order-based Python runner for a .tflite flatbuffer.

    Wraps ``ai_edge_litert.interpreter.Interpreter``: inputs are fed in
    declaration order (cast to the dtype the flatbuffer expects — e.g.
    int64 NumPy arrays are cast to the int32 tensors LiteRT uses after
    64-bit downcasting), outputs are returned in declaration order as
    NumPy arrays.

    Works identically for float32 and quantized models.

    Args:
        model_path:
            Path to a ``.tflite`` file.
        num_threads:
            Optional CPU thread count for the XNNPACK delegate.

    Example:
        >>> runner = LiteRTCallable("model_int8.tflite")
        >>> outputs = runner(mel_np, np.array([500], dtype=np.int32))
    """

    def __init__(self, model_path: Union[str, Path], num_threads: int | None = None):
        from ai_edge_litert.interpreter import Interpreter

        kwargs = {"model_path": str(model_path)}
        if num_threads is not None:
            kwargs["num_threads"] = num_threads
        self._interpreter = Interpreter(**kwargs)
        self._interpreter.allocate_tensors()
        self.input_details = self._interpreter.get_input_details()
        self.output_details = self._interpreter.get_output_details()
        self._input_shapes = [tuple(d["shape"]) for d in self.input_details]
        self._input_indices = [d["index"] for d in self.input_details]
        self._input_dtypes = [d["dtype"] for d in self.input_details]
        self._output_indices = [d["index"] for d in self.output_details]

    def __call__(self, *inputs) -> list:
        """Run inference; one positional input per model input tensor."""
        import numpy as np

        if len(inputs) != len(self.input_details):
            raise ValueError(
                f"Model expects {len(self.input_details)} inputs, got {len(inputs)}."
            )
        arrays = [
            np.asarray(value, dtype=dtype)
            for dtype, value in zip(self._input_dtypes, inputs)
        ]
        resized = False
        for index, expected_shape, array in zip(
            self._input_indices, self._input_shapes, arrays
        ):
            if array.shape != expected_shape:
                self._interpreter.resize_tensor_input(index, array.shape, strict=False)
                resized = True
        if resized:
            self._interpreter.allocate_tensors()
            self.input_details = self._interpreter.get_input_details()
            self.output_details = self._interpreter.get_output_details()
            self._input_shapes = [tuple(d["shape"]) for d in self.input_details]
            self._input_indices = [d["index"] for d in self.input_details]
            self._input_dtypes = [d["dtype"] for d in self.input_details]
            self._output_indices = [d["index"] for d in self.output_details]
        for index, array in zip(self._input_indices, arrays):
            self._interpreter.set_tensor(index, array)
        self._interpreter.invoke()
        return [self._interpreter.get_tensor(i) for i in self._output_indices]

    def run_streaming_arena(
        self,
        chunks: list,
        init_caches: tuple,
        num_levels: int,
    ) -> tuple[list, int]:
        """Run streaming chunks using zero-copy arena views for cache handoff.

        Halves cache memory copy traffic compared to ``set_tensor``/``get_tensor``
        while preserving bit-exact outputs. Views are always released before
        ``invoke()``.
        """
        import numpy as np

        n_caches = len(self._input_indices) - 1
        if len(init_caches) != n_caches:
            raise ValueError(
                f"Model expects {n_caches} cache tensors, got {len(init_caches)}."
            )
        expected_outputs = num_levels + 1 + n_caches
        if len(self._output_indices) != expected_outputs:
            raise ValueError(
                f"Model exposes {len(self._output_indices)} outputs, expected "
                f"{expected_outputs} ({num_levels} heads + 1 length + {n_caches} caches)."
            )
        head_out_indices = self._output_indices[:num_levels]
        len_out_index = self._output_indices[num_levels]
        cache_out_indices = self._output_indices[-n_caches:]
        cache_in_indices = self._input_indices[1:]
        cache_view_pairs = [
            (self._interpreter.tensor(src), self._interpreter.tensor(dst))
            for src, dst in zip(cache_out_indices, cache_in_indices)
        ]
        mel_in_index = self._input_indices[0]
        mel_dtype = self._input_dtypes[0]
        mel_view = self._interpreter.tensor(mel_in_index)

        # Seed initial cache state directly into input arena buffers.
        for (_, dst_fn), init_arr, dtype in zip(
            cache_view_pairs, init_caches, self._input_dtypes[1:]
        ):
            dst = dst_fn()
            np.copyto(dst, np.asarray(init_arr, dtype=dtype))
            del dst

        per_level = [[] for _ in range(num_levels)]
        encoder_len = 0
        for chunk in chunks:
            dst_mel = mel_view()
            np.copyto(dst_mel, np.asarray(chunk[None, :, :], dtype=mel_dtype))
            del dst_mel
            self._interpreter.invoke()
            for i, out_idx in enumerate(head_out_indices):
                per_level[i].append(self._interpreter.get_tensor(out_idx)[0])
            encoder_len = int(self._interpreter.get_tensor(len_out_index)[0])
            # Copy output cache slots directly into input cache slots (no Python temp arrays).
            for src_fn, dst_fn in cache_view_pairs:
                src, dst = src_fn(), dst_fn()
                np.copyto(dst, src)
                del src, dst

        logits = [np.concatenate(parts, axis=0) for parts in per_level]
        return logits, encoder_len

__all__ = [
    "MelSpectrogramExportWrapper",
    "prepare_encoder_for_export",
    "StreamingGeometry",
    "StreamingASRWrapper",
    "initial_cache_tensors",
    "initial_cache_arrays",
    "make_streaming_mel",
    "make_mel_chunks",
    "run_streaming",
    "list_tflite_tensors",
    "LiteRTCallable",
]
