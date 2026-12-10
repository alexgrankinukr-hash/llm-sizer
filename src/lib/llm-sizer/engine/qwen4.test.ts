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

  it('an M5 Max writes about 170 tok/s on MLX, and the index keeps it there at 64K', () => {
    const m5max = machineById('macbook-pro-m5-max-40c');
    const short = evaluateCell(q4, m5max, { ...base, memoryGb: 128, contextTokens: 1024 }, factors);
    const long = evaluateCell(q4, m5max, { ...base, memoryGb: 128, contextTokens: 65536 }, factors);
    // the oMLX community board: 178.1 and 163.8 at 1K on a 64 GB M5 Max (4bit-text build)
    expect(short.speed.tokS!).toBeGreaterThan(160);
    expect(short.speed.tokS!).toBeLessThan(180);
    expect(long.speed.tokS!).toBeGreaterThan(0.97 * short.speed.tokS!);
    expect(short.speed.expertRatio).toBeCloseTo(0.42, 2);
    expect(short.speed.notes.some((n) => n.includes('own measured runs'))).toBe(true);
  });

  it('chips it was not measured on keep the generic per-layer rate', () => {
    const el = factors.speed_model!.mlx.expert_layer!;
    expect(expertRatioOn(el, 'M5 Max (32-core GPU)', arch?.model_type)).toBeCloseTo(0.42, 2);
    expect(expertRatioOn(el, 'M5 Pro', arch?.model_type)).toBe(1);
    expect(expertRatioOn(el, 'M5 Max', 'qwen3_5_moe_text')).toBe(1);
    const pro = evaluateCell(q4, machineById('macbook-pro-m5-pro'), { ...base, memoryGb: 48 }, factors);
    expect(pro.speed.expertRatio).toBeUndefined();
    // the oMLX community board: 71.8 to 74.8 on the M5 Pro with the heavier oQ4e build
    expect(pro.speed.tokS!).toBeGreaterThan(75);
    expect(pro.speed.tokS!).toBeLessThan(95);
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
