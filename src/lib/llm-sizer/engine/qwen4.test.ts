import { describe, expect, it } from 'vitest';
import { evaluateCell, expertRatioOn, sparseBudgetOf, tableOnSsdGb } from './index';
import { loadFactors, loadModel, machineById, quantByLabel } from './__fixtures__/load';
import type { Settings } from './types';

const factors = loadFactors();
const q4 = loadModel('qwen4-35b-a3b');
const arch = q4.architecture;
const mlx4 = quantByLabel(q4, 'MLX-4bit', 'mlx-community/Qwen4-35B-A3B-4bit');
const base: Omit<Settings, 'memoryGb'> = { workApps: 0, override: false, contextTokens: 32768, kvBits: 16, runtime: 'mlx', qualityFloorBits: 2, quant: mlx4 };

describe('Qwen 4 35B-A3B (METHODOLOGY §5, §6.1)', () => {
  it('reads as a known architecture with an n-gram table and a 2,048-token index', () => {
    expect(arch?.model_type).toBe('qwen4_moe_text');
    expect(tableOnSsdGb(mlx4, arch, 'mlx')).toBeCloseTo(11.51, 2);
    // a GGUF file keeps the table inside its shards; a machine with no MLX engine loads the MLX file whole
    expect(tableOnSsdGb(quantByLabel(q4, 'UD-IQ4_XS'), arch, 'mlx')).toBe(0);
    expect(tableOnSsdGb(mlx4, arch, 'gguf')).toBe(0);
    expect(sparseBudgetOf(arch)).toBe(2048);
  });

  it('a 32 GB Mac runs the 4-bit MLX file at 32K with the table on the SSD, as oMLX does', () => {
    for (const id of ['macbook-air-m5', 'mac-mini-m6']) {
      const cell = evaluateCell(q4, machineById(id), { ...base, memoryGb: 32 }, factors);
      expect(cell.verdict, id).toBe('runs');
      expect(cell.need.totalGb).toBeGreaterThan(22.5);
      expect(cell.need.totalGb).toBeLessThan(24);
      expect(cell.need.ssdGb).toBeCloseTo(11.51, 2);
      expect(cell.flags).toContain('table-on-ssd');
      expect(cell.flags).not.toContain('assumed');
    }
  });

  it('an M5 Max writes about 150 tok/s on a short prompt with the table on the SSD, and slows as the context grows (0.21)', () => {
    const m5max = machineById('macbook-pro-m5-max-40c');
    const at = (contextTokens: number) => evaluateCell(q4, m5max, { ...base, memoryGb: 128, contextTokens }, factors).speed;
    // the maintainer's M5 Max, SSD N-gram Offload on: 149.5 and 151.2 short, 123.5 at 8K, 122.3 at 32K, 111.8 at 64K, 91.9 at 103K
    const [short, k8, k32, k64, k103] = [1024, 8000, 32000, 64000, 103040].map(at);
    expect(short.tokS!).toBeGreaterThan(142);
    expect(short.tokS!).toBeLessThan(158);
    for (const [s, measured] of [[k8, 123.53], [k32, 122.29], [k64, 111.75], [k103, 91.91]] as const) expect(Math.abs(s.tokS! / measured - 1)).toBeLessThan(0.06);
    expect(k8.tokS!).toBeLessThan(0.9 * short.tokS!);
    expect(k103.tokS!).toBeLessThan(k64.tokS!);
    expect(short.expertRatio).toBeCloseTo(0.42, 2);
    expect(short.notes.some((n) => n.includes('own measured runs'))).toBe(true);
    expect(short.notes.some((n) => n.includes('read from the SSD'))).toBe(true);
    expect(k32.notes.some((n) => n.includes('picking them costs'))).toBe(true);
    expect(k32.notes.some((n) => n.startsWith('provisional'))).toBe(false);
  });

  it('chips it was not measured on keep the generic per-layer rate; the M5 Ultra has its own and writes above the M5 Max', () => {
    const el = factors.speed_model!.mlx.expert_layer!;
    expect(expertRatioOn(el, 'M5 Max (32-core GPU)', arch?.model_type)).toBeCloseTo(0.42, 2);
    expect(expertRatioOn(el, 'M5 Pro', arch?.model_type)).toBe(1);
    expect(expertRatioOn(el, 'M5 Max', 'qwen3_5_moe_text')).toBe(1);
    expect(expertRatioOn(el, 'M5 Ultra', arch?.model_type)).toBeCloseTo(0.5, 2);
    const pro = evaluateCell(q4, machineById('macbook-pro-m5-pro'), { ...base, memoryGb: 48 }, factors);
    expect(pro.speed.expertRatio).toBeUndefined();
    // the oMLX community board: 68.8 at 32K and 71.8 at 8K on a 16-core M5 Pro with the heavier oQ4e build
    expect(pro.speed.tokS!).toBeGreaterThan(65);
    expect(pro.speed.tokS!).toBeLessThan(80);
    const m5max = machineById('macbook-pro-m5-max-40c');
    const ultra = machineById('mac-studio-m5-ultra');
    for (const contextTokens of [8192, 32768, 131072]) {
      const max = evaluateCell(q4, m5max, { ...base, memoryGb: 128, contextTokens }, factors).speed.tokS!;
      const u = evaluateCell(q4, ultra, { ...base, memoryGb: 512, contextTokens }, factors).speed.tokS!;
      expect(u, `${contextTokens}`).toBeGreaterThan(1.1 * max);
    }
  });

  it('M2 to M4 take the M5 costs of picking tokens as a floor, marked provisional; the M1 and the M5 have their own (0.21)', () => {
    const t = factors.speed_model!.mlx.sparse_by_architecture!.qwen4_moe;
    const cell = (id: string, memoryGb: number, contextTokens: number) => evaluateCell(q4, machineById(id), { ...base, memoryGb, contextTokens }, factors).speed;
    const provisional = (s: { notes: string[] }) => s.notes.some((n) => n.startsWith('provisional'));
    for (const [id, gb] of [['macbook-pro-m2-max', 96], ['macbook-pro-m3-max-40c', 128], ['macbook-pro-m4-max-40c', 128], ['macbook-pro-m4-pro', 48]] as const) {
      const s8 = cell(id, gb, 8192);
      const s32 = cell(id, gb, 32768);
      expect(provisional(s32), id).toBe(true);
      // the floor: the M5's step and index, so these chips slow with context, but no faster than the M5's costs say
      const extra = 1000 / s32.tokS! - 1000 / s8.tokS!;
      expect(extra, id).toBeCloseTo(t.index_ms_per_32k.M5.value * (32768 - 8192) / 32768, 2);
    }
    expect(provisional(cell('macbook-pro-m1-pro', 32, 32768))).toBe(false);
    expect(provisional(cell('macbook-pro-m1-max', 64, 32768))).toBe(false);
    expect(provisional(cell('macbook-pro-m5-pro', 64, 32768))).toBe(false);
    // within the index budget there is no step to charge and nothing to mark
    expect(provisional(cell('macbook-pro-m4-max-40c', 128, 2048))).toBe(false);
  });

  it('reading: its own D0 and, on the M1 and M2, its own MLX rate put a 16-core M1 Pro near its measured waits (0.21)', () => {
    const pf = factors.prefill!;
    expect(pf.context.by_model?.['qwen4-35b-a3b']?.mlx?.d0_tokens).toBeGreaterThan(300000);
    expect(pf.mlx_by_model?.['qwen4-35b-a3b']?.m1_m2?.factor).toBeGreaterThan(0.65);
    const m1pro = machineById('macbook-pro-m1-pro');
    const p = evaluateCell(q4, m1pro, { ...base, memoryGb: 32 }, factors).prefill!;
    // the Sizer's 32 GB M1 Pro reads on the 14-core bin; the measured session is the 16-core (oMLX qeuuhgsp): 79.5 s at 32K
    expect(p.parts?.cores).toBe(14);
    const wait16 = p.upgrade!.waits.find((w) => w.tokens === 32768)!.seconds;
    expect(Math.abs(wait16 / 79.5 - 1)).toBeLessThan(0.08);
    expect(p.notes.some((n) => n.includes('own MLX reading rate'))).toBe(true);
    // the M5 Max ladder: 26.75 s for a 130K document
    const m5 = evaluateCell(q4, machineById('macbook-pro-m5-max-40c'), { ...base, memoryGb: 128 }, factors).prefill!;
    expect(Math.abs(m5.waits.find((w) => w.tokens === 131072)!.seconds / 26.75 - 1)).toBeLessThan(0.08);
  });

  it('GGUF on the DGX Spark stays within 20 % of the published llama.cpp run', () => {
    const q4km = quantByLabel(q4, 'Q4_K_M', 'ggml-org/Qwen4-35B-A3B-GGUF');
    const cell = evaluateCell(q4, machineById('nvidia-dgx-spark'), { ...base, memoryGb: 128, runtime: 'gguf', contextTokens: 4096, quant: q4km }, factors);
    expect(cell.verdict).toBe('runs');
    // Sebastian Raschka, 4 Dec 2026: 56.8 tok/s at a 4,096-token prompt, 32.7 GiB (35.1 GB) peak with the table in memory
    expect(cell.speed.tokS! / 56.8).toBeLessThan(1.2);
    expect(cell.need.totalGb).toBeGreaterThan(33.5);
    expect(cell.need.totalGb).toBeLessThan(36.5);
  });
});
