import { defineConfig } from 'vitest/config';

// Unit tests for the LLM Sizer engine and the guide structure helpers (pure TypeScript, no environment).
// Kept on the plain Vite config on purpose: these must run without the Astro plugins.
export default defineConfig({
  test: {
    include: ['src/lib/llm-sizer/**/*.test.ts', 'src/lib/guide-structure.test.ts', 'src/lib/remark-callouts.test.ts', 'src/lib/remark-strip-comments.test.ts', 'src/lib/visits.test.ts', 'src/lib/launch-price.test.ts', 'src/lib/checkout-price.test.ts', 'src/lib/refund.test.ts', 'src/lib/video-views.test.ts', 'src/lib/free-chapter.test.ts', 'src/lib/editions.test.ts', 'src/lib/lead-quality.test.ts', 'src/lib/lead-flows.test.ts', 'src/lib/leads-export.test.ts', 'src/lib/admin-leads-route.test.ts', 'src/lib/magic-link.test.ts', 'src/lib/lead-stats.test.ts', 'src/lib/members.test.ts', 'src/lib/member-gate.test.ts'],
    environment: 'node',
  },
});
