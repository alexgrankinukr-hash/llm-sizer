import { describe, expect, it } from 'vitest';
import { NGRAM_TABLE_FILES } from './constants';
import { evaluateCell, fileTableOf, neededMemory, readBits, tableOnSsdGb } from './index';
import { loadFactors, loadModel, machineById, quantByLabel } from './__fixtures__/load';
import type { Settings } from './types';

const factors = loadFactors();
const v41 = loadModel('deepseek-v4.1-flash-1017');
const v41Dec = loadModel('deepseek-v4.1-flash-1214');
const arch = v41.architecture;
const base: Omit<Settings, 'memoryGb'> = { workApps: 0, override: false, contextTokens: 32768, kvBits: 16, runtime: 'gguf', qualityFloorBits: 2 };

describe('DeepSeek V4.1 Flash: the Engram table stays on the SSD (METHODOLOGY §5)', () => {
  it('knows each file\'s table from its own tensor table, and nothing else', () => {
    expect(fileTableOf(quantByLabel(v41, 'UD-Q8_K_XL'), arch)).toEqual({ gb: 202.76, format: 'MXFP8', params: 196_613_849_600 });
    expect(fileTableOf(quantByLabel(v41, 'UD-IQ2_XXS'), arch)?.gb).toBe(135.17);
    expect(fileTableOf(quantByLabel(v41, 'UD-IQ3_XXS'), arch)?.gb).toBe(161.28);
    expect(fileTableOf(quantByLabel(v41, 'Q2_K', 'ggml-org/DeepSeek-V4.1-Flash-1017-GGUF'), arch)).toMatchObject({ gb: 110.6, format: 'IQ4_NL' });
    // the FP8 checkpoint is not a GGUF file llama.cpp memory-maps; a same-named file from another repo is not known
    expect(fileTableOf(quantByLabel(v41, 'FP8'), arch)).toBeNull();
    expect(fileTableOf({ ...quantByLabel(v41, 'UD-Q4_K_XL'), repo: 'someone/DeepSeek-V4.1-Flash-1017-GGUF' }, arch)).toBeNull();
    // another model with the same file name has no table
    expect(fileTableOf({ ...quantByLabel(v41, 'UD-Q4_K_XL') }, { model_type: 'deepseek_v4' })).toBeNull();
  });

  it('every listed file sits inside its download, and the table is the same tensor at the same format', () => {
    for (const entry of NGRAM_TABLE_FILES) {
      for (const f of entry.files) {
        const q = [...v41.quants, ...v41Dec.quants].find((x) => x.repo === f.repo && x.label === f.label);
        expect(q, `${f.repo} ${f.label}`).toBeDefined();
        expect(f.tableGb).toBeLessThan(q!.size_gb);
      }
      const byFormat = new Map<string, Set<number>>();
      for (const f of entry.files) byFormat.set(f.format, (byFormat.get(f.format) ?? new Set()).add(f.tableGb));
      for (const sizes of byFormat.values()) expect(sizes.size).toBe(1);
    }
  });

  it('counts the table on the SSD on every machine, Mac or not', () => {
    const q8 = quantByLabel(v41, 'UD-Q8_K_XL');
    expect(tableOnSsdGb(q8, arch, 'mlx')).toBe(202.76);
    expect(tableOnSsdGb(q8, arch, 'gguf')).toBe(202.76);
    const need = neededMemory(q8, arch, 32768, 16, 498, undefined, null, undefined, 'gguf');
    expect(need.weightsGb).toBeCloseTo(508.38 - 202.76, 2);
    expect(need.ssdGb).toBe(202.76);
  });

  it('the feedback case: a 512 GB M5 Ultra runs the Q8 file at 256K, about 322 GB, flagged MXFP8', () => {
    const ultra = machineById('mac-studio-m5-ultra');
    const cell = evaluateCell(v41, ultra, { ...base, memoryGb: 512, contextTokens: 262144, quant: quantByLabel(v41, 'UD-Q8_K_XL') }, factors);
    expect(cell.verdict).toBe('runs');
    expect(cell.need.totalGb).toBeGreaterThan(315);
    expect(cell.need.totalGb).toBeLessThan(330);
    expect(cell.flags).toEqual(expect.arrayContaining(['table-on-ssd-lazy', 'table-mxfp8']));
    expect(cell.flags).not.toContain('table-on-ssd');
  });

  it('a 256 GB M5 Ultra gets a smaller file whose table runs on mainline llama.cpp', () => {
    const cell = evaluateCell(v41, machineById('mac-studio-m5-ultra'), { ...base, memoryGb: 256, quant: quantByLabel(v41, 'UD-Q4_K_XL') }, factors);
    expect(cell.verdict).toBe('compromise');
    const fixed = cell.fix!.changes.find((c) => c.kind === 'quant');
    expect(fixed && fixed.kind === 'quant' ? fixed.quant.label : null).toBe('UD-IQ3_XXS');
    expect(cell.flags).toContain('table-on-ssd-lazy');
    expect(cell.flags).not.toContain('table-mxfp8');
  });

  it('the 1214 release: every GGUF file is listed, and the 4-bit one keeps its table in a format mainline llama.cpp reads', () => {
    for (const q of v41Dec.quants.filter((x) => x.format === 'gguf')) expect(fileTableOf(q, v41Dec.architecture), `${q.repo} ${q.label}`).not.toBeNull();
    expect(fileTableOf(quantByLabel(v41Dec, 'UD-Q4_K_XL'), v41Dec.architecture)).toMatchObject({ gb: 208.9, format: 'Q8_0' });
    const cell = evaluateCell(v41Dec, machineById('mac-studio-m5-ultra'), { ...base, memoryGb: 512, quant: quantByLabel(v41Dec, 'UD-Q4_K_XL') }, factors);
    expect(cell.verdict).toBe('runs');
    expect(cell.need.weightsGb).toBeCloseTo(506.85 - 208.9, 2);
    expect(cell.flags).toContain('table-on-ssd-lazy');
    expect(cell.flags).not.toContain('table-mxfp8');
  });

  it('a word reads the weights without the table: bits per weight leave it out', () => {
    const q4 = quantByLabel(v41, 'UD-Q4_K_XL');
    expect(q4.bits).toBe(5.25);
    expect(readBits(q4, arch, v41.params_total)).toBeCloseTo(((500.71 - 202.76) * 8) / (763.205315794 - 196.6138496), 2);
    // an unlisted file keeps its own figure
    const fp8 = quantByLabel(v41, 'FP8');
    expect(readBits(fp8, arch, v41.params_total)).toBe(fp8.bits);
  });
});

describe('Qwen 3.8 Flash Next keeps its own rule', () => {
  it('its GGUF files are not listed; its MLX file still leaves 28.3 % on the SSD on a Mac', () => {
    const fn = loadModel('qwen3.8-flash-next');
    const gguf = fn.quants.find((q) => q.format === 'gguf')!;
    const mlx = fn.quants.find((q) => q.format === 'mlx')!;
    expect(fileTableOf(gguf, fn.architecture)).toBeNull();
    expect(tableOnSsdGb(gguf, fn.architecture, 'mlx')).toBe(0);
    expect(tableOnSsdGb(mlx, fn.architecture, 'mlx')).toBeCloseTo(mlx.size_gb * 0.283, 6);
    expect(readBits(mlx, fn.architecture, fn.params_total)).toBe(mlx.bits);
  });
});
