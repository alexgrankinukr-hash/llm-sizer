/**
 * Constants of the LLM Sizer engine. Every number here is explained in METHODOLOGY.md; change both together.
 */

/** macOS itself, always (METHODOLOGY §4). */
export const OS_BASE_GB = 6;

/** OS + runtime reserve on prebuilt unified boxes such as the DGX Spark (METHODOLOGY §7). */
export const PREBUILT_RESERVE_GB = 8;

/** App budgets for the "I'll also use this machine for work" toggle (METHODOLOGY §4). */
export const APPS_GB = { off: 0, light: 8, typical: 16, heavy: 24 } as const;

/**
 * Memory sizes are quoted in binary gigabytes (a "48 GB" Mac has 48 GiB = 51.5 GB), file sizes in decimal GB.
 * Every reserve and comparison converts the machine's size with this factor first (METHODOLOGY §4).
 */
export const GIB_IN_GB = 1.073741824;

/**
 * macOS default GPU memory limit (Metal's recommended working set) as macOS 26 sets it: a whole percentage of the
 * nominal size that steps up once per doubling, each tier applying from its size up to the next (METHODOLOGY §4).
 * Logged values, each a whole percent rounded up to a 16 KB page: 8 GB 66.67 % (5,726.63 MB); 16 GB 74 %
 * (12,713,115,648 bytes); 32 and 48 GB 78 % (26,800,603,136 / 40,200,896,512); 64 GB 81 % (55,662,788,608);
 * 128 GB 84 % (115,448,725,504); 256 GB 87 % (239,143.78 MB). The steps fall between sizes Apple sells.
 */
export const GPU_CAP_TIERS: readonly { fromGb: number; share: number }[] = [
  { fromGb: 0, share: 2 / 3 },
  { fromGb: 16, share: 0.74 },
  { fromGb: 32, share: 0.78 },
  { fromGb: 64, share: 0.81 },
  { fromGb: 128, share: 0.84 },
  { fromGb: 256, share: 0.87 },
];
/** macOS never holds back more than this many binary GB from the GPU: a 512 GB Studio's limit is 464 GiB (498,216.21 MB). */
export const GPU_CAP_MAX_HELD_GB = 48;

/** Working buffers: max(1 GB, 5 % of weights), capped at 16 GB (METHODOLOGY §5). */
export const BUFFER_MIN_GB = 1;
export const BUFFER_PCT = 0.05;
export const BUFFER_CAP_GB = 16;

/**
 * Memory policy margins (METHODOLOGY §4 and §5). These are safety margins, not measured facts, and are labelled as such.
 * `bufferCapGb: null` means no cap. The MLX scratch term is what MLX's prompt processing allocates at long context,
 * per 1K tokens beyond `mlxScratchFromTokens`, on Apple chips before the M5 (and any chip whose generation cannot be
 * read) and on the M5 and later (`mlxScratchGbPer1kM5`); the override reserve is what macOS actually keeps once the GPU
 * limit is lifted, as a share of the machine's memory (the larger of it and `osBaseGb` applies).
 */
export interface MemoryPolicy {
  /** buffers = min(cap, max(min, base + pct × weights)) */
  bufferMinGb: number;
  bufferBaseGb: number;
  bufferPct: number;
  bufferCapGb: number | null;
  mlxScratchGbPer1k: number;
  mlxScratchGbPer1kM5: number;
  mlxScratchFromTokens: number;
  osBaseGb: number;
  osReservePctOnOverride: number;
}
/** The margins the tool shipped with through METHODOLOGY 0.8: max(1 GB, 5 % of weights) capped at 16 GB, no scratch term, 6 GB for macOS. */
export const MEMORY_POLICY_V08: MemoryPolicy = { bufferMinGb: 1, bufferBaseGb: 0, bufferPct: 0.05, bufferCapGb: 16, mlxScratchGbPer1k: 0, mlxScratchGbPer1kM5: 0, mlxScratchFromTokens: 8192, osBaseGb: 6, osReservePctOnOverride: 0 };
/**
 * The margins in force since METHODOLOGY 0.9: buffers of 1.5 GB plus 1 % of the weights (measured working room sits
 * near 0.4 GB on a 224 GB model and near 1.6 GB on a 16 GB one), 0.15 GB of MLX prompt scratch per 1K tokens beyond 8K
 * (the growth measured on the 27B and 397B MLX sweeps), and macOS keeping 5.5 % of the memory once the GPU limit is
 * lifted (27 to 30 GB observed on a 512 GB Studio). Since 0.17.4 the scratch is charged on chips before the M5 only:
 * it is the score matrix MLX builds for a head-dim-256 prompt chunk, which MLX 0.32.2 and oMLX 0.7.0 compute fused or
 * tiled on the M5 (oMLX 0.7.1rc1 peaks grow by the context cache alone from 4K to 200K on an M5 Max).
 */
export const MEMORY_POLICY: MemoryPolicy = { bufferMinGb: 0, bufferBaseGb: 1.5, bufferPct: 0.01, bufferCapGb: null, mlxScratchGbPer1k: 0.15, mlxScratchGbPer1kM5: 0, mlxScratchFromTokens: 8192, osBaseGb: 6, osReservePctOnOverride: 0.055 };

/**
 * Architectures with an n-gram table that Mac engines keep on the SSD when they run an MLX file (METHODOLOGY §5), keyed
 * on the config's model_type, with the table's share of the file. Qwen 3.8 Flash Next (qwen4_exp): 51B of its 180B
 * parameters. oMLX, MTPLX and mlx-serve page the table from the SSD, so the 111.5 GB mlx-community 4-bit file holds
 * about 80 GB in memory (oMLX peaks 75 GiB; 69 to 79 GiB on the 106 GB oQ4e build). Qwen 4 35B-A3B (qwen4_moe): its
 * per-layer n-gram embedding is 11.52 of the 32.15 GB mlx-community 4-bit file (read from the file's tensor table). oMLX
 * loads it whole when there is room and moves it to the SSD when there is not (SSD N-gram Offload, forced on when the
 * model would not fit), so the tool counts the smaller need: what a 32 GB Mac runs it with. Mirrored in speed_model.py.
 */
export const NGRAM_TABLES: readonly { modelTypePrefix: string; share: number }[] = [
  { modelTypePrefix: 'qwen4_exp', share: 0.283 },
  { modelTypePrefix: 'qwen4_moe', share: 0.358 },
];

/** The table formats a GGUF file can store an n-gram table in; MXFP8 is the lossless copy of the checkpoint's own. */
export type NgramTableFormat = 'IQ4_NL' | 'Q5_K' | 'Q6_K' | 'Q8_0' | 'MXFP8' | 'BF16';

/**
 * GGUF files whose n-gram table llama.cpp reads from the SSD on any machine (METHODOLOGY §5), keyed on the config's
 * model_type, with the table's size in each file. DeepSeek V4.1 Flash (deepseek_v41): two Engram tables of 196.6B
 * parameters in all (768,022,850 rows × 256, engram_num_embeddings × engram_head_dim), stored as one
 * `per_layer_token_embd.weight` tensor whose format the quantizer picks, so its share of a file runs from 22 to 47 %.
 * llama.cpp memory-maps the file and, with `--lazy-mode on`, reads the few rows each word needs from the SSD
 * (V4.1 in mainline since 25 Oct 2026, PR #31086; Unsloth's guide). An MXFP8 table needs Unsloth's build (PR #30817):
 * mainline reads it as F8_E4M3 and writes wrong output without an error. Sizes read from each file's own tensor table,
 * 16 Nov 2026 (the 1214 files' on 22 Dec); a file not listed is counted whole. Mirrored in speed_model.py.
 */
export const NGRAM_TABLE_FILES: readonly { modelTypePrefix: string; tableParams: number; files: readonly { repo: string; label: string; tableGb: number; format: NgramTableFormat }[] }[] = [
  {
    modelTypePrefix: 'deepseek_v41',
    tableParams: 196_613_849_600,
    files: [
      { repo: 'unsloth/DeepSeek-V4.1-Flash-1017-GGUF', label: 'UD-IQ1_S', tableGb: 110.6, format: 'IQ4_NL' },
      { repo: 'unsloth/DeepSeek-V4.1-Flash-1017-GGUF', label: 'UD-IQ1_M', tableGb: 110.6, format: 'IQ4_NL' },
      { repo: 'unsloth/DeepSeek-V4.1-Flash-1017-GGUF', label: 'UD-IQ2_XXS', tableGb: 135.17, format: 'Q5_K' },
      { repo: 'unsloth/DeepSeek-V4.1-Flash-1017-GGUF', label: 'UD-Q2_K_XL', tableGb: 135.17, format: 'Q5_K' },
      { repo: 'unsloth/DeepSeek-V4.1-Flash-1017-GGUF', label: 'UD-IQ3_XXS', tableGb: 161.28, format: 'Q6_K' },
      { repo: 'unsloth/DeepSeek-V4.1-Flash-1017-GGUF', label: 'UD-IQ3_S', tableGb: 161.28, format: 'Q6_K' },
      { repo: 'unsloth/DeepSeek-V4.1-Flash-1017-GGUF', label: 'UD-Q3_K_XL', tableGb: 202.76, format: 'MXFP8' },
      { repo: 'unsloth/DeepSeek-V4.1-Flash-1017-GGUF', label: 'UD-Q4_K_XL', tableGb: 202.76, format: 'MXFP8' },
      { repo: 'unsloth/DeepSeek-V4.1-Flash-1017-GGUF', label: 'UD-Q8_K_XL', tableGb: 202.76, format: 'MXFP8' },
      { repo: 'ggml-org/DeepSeek-V4.1-Flash-1017-GGUF', label: 'Q2_K_S', tableGb: 110.6, format: 'IQ4_NL' },
      { repo: 'ggml-org/DeepSeek-V4.1-Flash-1017-GGUF', label: 'Q2_K', tableGb: 110.6, format: 'IQ4_NL' },
      { repo: 'unsloth/DeepSeek-V4.1-Flash-1214-GGUF', label: 'UD-IQ1_S', tableGb: 110.6, format: 'IQ4_NL' },
      { repo: 'unsloth/DeepSeek-V4.1-Flash-1214-GGUF', label: 'UD-IQ1_M', tableGb: 110.6, format: 'IQ4_NL' },
      { repo: 'unsloth/DeepSeek-V4.1-Flash-1214-GGUF', label: 'UD-IQ2_XXS', tableGb: 135.17, format: 'Q5_K' },
      { repo: 'unsloth/DeepSeek-V4.1-Flash-1214-GGUF', label: 'UD-Q2_K_XL', tableGb: 135.17, format: 'Q5_K' },
      { repo: 'unsloth/DeepSeek-V4.1-Flash-1214-GGUF', label: 'UD-IQ3_XXS', tableGb: 161.28, format: 'Q6_K' },
      { repo: 'unsloth/DeepSeek-V4.1-Flash-1214-GGUF', label: 'UD-IQ3_S', tableGb: 161.28, format: 'Q6_K' },
      { repo: 'unsloth/DeepSeek-V4.1-Flash-1214-GGUF', label: 'UD-Q3_K_XL', tableGb: 208.9, format: 'Q8_0' },
      { repo: 'unsloth/DeepSeek-V4.1-Flash-1214-GGUF', label: 'UD-Q4_K_XL', tableGb: 208.9, format: 'Q8_0' },
      { repo: 'unsloth/DeepSeek-V4.1-Flash-1214-GGUF', label: 'UD-Q8_K_XL', tableGb: 202.76, format: 'MXFP8' },
      { repo: 'unsloth/DeepSeek-V4.1-Flash-1214-GGUF', label: 'Q8_0', tableGb: 208.9, format: 'Q8_0' },
      { repo: 'unsloth/DeepSeek-V4.1-Flash-1214-GGUF', label: 'BF16', tableGb: 393.23, format: 'BF16' },
      { repo: 'ggml-org/DeepSeek-V4.1-Flash-1214-GGUF', label: 'Q2_K_S', tableGb: 110.6, format: 'IQ4_NL' },
      { repo: 'ggml-org/DeepSeek-V4.1-Flash-1214-GGUF', label: 'Q2_K', tableGb: 110.6, format: 'IQ4_NL' },
    ],
  },
];

/**
 * Sparse-attention architectures whose MLX engines read only part of the cache per generated token (METHODOLOGY §6.1),
 * keyed on the config's model_type, with the tokens the attention reads. Qwen 3.8 Flash Next (qwen4_exp): an index over
 * the whole context picks 2,048 cached tokens for each of its 12 attention layers (`indexer_budget` in its config), so
 * oMLX writes 68.5 tok/s at 32K and 64 at 128K on an M5 Max where a full read gave 57 and 40. GLM-5.x, DeepSeek V4
 * and MiniMax M3 carry similar indexes but have no long-context run to check them against, so they are not listed.
 * Qwen 4 35B-A3B (qwen4_moe) carries the same index with the same budget, on 10 of its 40 layers. Mirrored in speed_model.py.
 */
export const SPARSE_ATTENTION: readonly { modelTypePrefix: string; budgetTokens: number }[] = [
  { modelTypePrefix: 'qwen4_exp', budgetTokens: 2048 },
  { modelTypePrefix: 'qwen4_moe', budgetTokens: 2048 },
];

/**
 * Architectures whose small-mixture MLX cost per expert layer is fitted on their own rows, as a ratio to the chip
 * generation's rate (`factors.json › speed_model.mlx.expert_layer.by_architecture`), instead of joining the generation's
 * fit (METHODOLOGY §6.1). Qwen 4 35B-A3B runs its 40 expert layers at about 0.4 of the rate the other small mixtures on
 * an M5 Max fit to. Mirrored in speed_model.py.
 */
export const EXPERT_LAYER_OWN_RATIO: readonly string[] = ['qwen4_moe'];

/**
 * Sparse-attention architectures whose MLX context costs are fitted on their own rows (0.21; `factors.json ›
 * speed_model.mlx.sparse_by_architecture`, METHODOLOGY §6.1): picking the cached tokens costs a step once the context
 * passes the index budget and a cost per 32K of the whole context after that, by chip generation, and reading the n-gram
 * table's rows from the SSD costs a fixed time per word. Qwen 4 35B-A3B writes 151 tok/s on a short prompt on an M5 Max
 * and 123.5 at 8K, 111.8 at 64K and 91.9 at 103K, so its writing does not hold flat the way Flash Next's does. Mirrored
 * in speed_model.py.
 */
export const SPARSE_OWN_TERMS: readonly string[] = ['qwen4_moe'];

/** "Runs" needs at most this share of the available memory; up to 100 % is "tight" (METHODOLOGY §5). */
export const RUNS_HEADROOM = 0.9;

/** The automatic fix search never proposes a build under this many nominal bits per weight (METHODOLOGY §5). */
export const MIN_FIX_NOMINAL_BITS = 2;

/** Context lengths offered as chips in the table. */
export const CONTEXT_CHIPS = [8192, 32768, 131072, 262144] as const;

/** The MLX runtime factor applies in full up to the first value and fades linearly to 1.0 at the second (METHODOLOGY §6.2). */
export const MLX_FADE_TOKENS: readonly [number, number] = [24000, 36000];

/** Draft-model acceleration helps little when a mixture-of-experts model has fewer active parameters than this (billions). */
export const SMALL_ACTIVE_B = 6;

/** Dense models with at least this many parameters (billions) get the larger MLX factor. */
export const MLX_DENSE_SPLIT_B = 14;

/** Costs of the changes the fix search may propose; the cheapest combination that fits wins (METHODOLOGY §5). */
export const FIX_COST = {
  closeApps: 1,
  override: 2,
  contextStep: 4,
  quant: 8,
  quantUnder3Bits: 1,
  ssdPaged: 16,
  tight: 0.5,
} as const;

/**
 * Reference-quant preferences. The nightly export applies the same lists (`export.py`) and ships the
 * result as `reference`; the engine uses these only for custom models that have no export record.
 */
export const REF_4BIT = ['Q4_K_M', 'UD-Q4_K_XL', 'UD-Q4_K_M', 'Q4_K_S', 'IQ4_XS', 'MLX-4bit', 'Q4_0', 'MXFP4', 'MXFP4_MOE', 'MLX-MXFP4', 'NVFP4', 'MLX-NVFP4'] as const;
export const REF_8BIT = ['Q8_0', 'MLX-8bit', 'UD-Q8_K_XL', 'FP8', 'MLX-MXFP8', 'MXFP8'] as const;
export const REF_MLX_4BIT = ['MLX-4bit', 'MLX-MXFP4', 'MLX-NVFP4'] as const;
export const QUANTIZER_PREFERENCE = ['lmstudio-community', 'unsloth', 'bartowski', 'ggml-org', 'mlx-community', 'official'] as const;

/** A "Q8" file with fewer effective bits than this is a re-pack of 4-bit weights, not a higher-quality build. */
export const Q8_REPACK_BITS = 6;

/** Decimal gigabytes, as everywhere in the exported data. */
export const BYTES_PER_GB = 1e9;

/** Linked machines: at most this many identical machines in one pool (METHODOLOGY §4). */
export const CLUSTER_MAX_MACHINES = 4;

/**
 * Linked-machine memory margins (METHODOLOGY §4 and §5). Policy, like MEMORY_POLICY: 2 GB per machine for the link's
 * buffers (assumed); shards pack 5 % looser on a layer split (measured: exo split a 540 GB model into 2 × 280 GB) and
 * 8 % looser under tensor parallel (measured: Kimi K3 on four M3 Ultras held 420.8 GB per machine against a 363 GB share).
 */
export interface ClusterPolicy {
  overheadGbPerMachine: number;
  weightsOverhead: { layer: number; tensor: number };
}
export const CLUSTER_POLICY: ClusterPolicy = { overheadGbPerMachine: 2, weightsOverhead: { layer: 0.05, tensor: 0.08 } };
