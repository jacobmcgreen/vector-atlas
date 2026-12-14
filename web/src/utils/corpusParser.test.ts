import { describe, expect, it } from 'vitest';
import { deriveTitle, parseCorpusFile, SAMPLE_CORPORA } from './corpusParser';

describe('corpusParser', () => {
  describe('markdown parsing', () => {
    it('splits by #, ##, and ### headings and skips empty sections', () => {
      const md = [
        '# Architecture Overview',
        '',
        '## Consensus Layer',
        'Raft elects a single leader per term using randomized timeouts.',
        '',
        '### Empty Subsection',
        '',
        '### Storage Engine',
        'WAL records are flushed sequentially before acknowledging writes.',
        '',
        '```bash',
        '# This comment inside a code fence must not split the section',
        'cargo test --workspace',
        '```',
      ].join('\n');

      const docs = parseCorpusFile('notes.markdown', md);
      expect(docs).toHaveLength(2);
      expect(docs[0]).toEqual({
        title: 'Consensus Layer',
        abstract_text: 'Raft elects a single leader per term using randomized timeouts.',
      });
      expect(docs[1].title).toBe('Storage Engine');
      expect(docs[1].abstract_text).toContain('# This comment inside a code fence');
      expect(docs[1].abstract_text).toContain('cargo test --workspace');
    });

    it('falls back to double-newline paragraphs when no headings are present', () => {
      const md = [
        'First paragraph about HNSW graphs and small-world navigation.',
        '',
        'Second paragraph covering PQ8 product quantization.',
      ].join('\n');

      const docs = parseCorpusFile('plain.md', md);
      expect(docs).toHaveLength(2);
      expect(docs[0].title).toBe('First paragraph about HNSW graphs and small-world navigation.');
      expect(docs[1].abstract_text).toBe('Second paragraph covering PQ8 product quantization.');
    });
  });

  describe('json parsing', () => {
    it('parses arrays of objects with varied field aliases and optional category', () => {
      const json = JSON.stringify([
        {
          title: 'PagedAttention',
          abstract_text: 'Virtualizes KV cache blocks to reduce fragmentation.',
          category: 'Serving',
        },
        {
          name: 'AWQ',
          content: 'Protects salient weight channels during INT4 quantization.',
        },
        {
          id: 42,
          body: 'Speculative decoding verifies draft tokens in parallel.',
        },
        {
          title: 'Missing body should be skipped',
          text: '   ',
        },
      ]);

      const docs = parseCorpusFile('notes.json', json);
      expect(docs).toEqual([
        {
          title: 'PagedAttention',
          abstract_text: 'Virtualizes KV cache blocks to reduce fragmentation.',
          category: 'Serving',
        },
        {
          title: 'AWQ',
          abstract_text: 'Protects salient weight channels during INT4 quantization.',
        },
        {
          title: '42',
          abstract_text: 'Speculative decoding verifies draft tokens in parallel.',
        },
      ]);
    });

    it('parses arrays of strings', () => {
      const json = JSON.stringify([
        'Short note.\nAdditional details on SIMD distance kernels.',
        '',
        'Vector clocks track causal ordering across distributed replicas.',
      ]);

      const docs = parseCorpusFile('strings.json', json);
      expect(docs).toHaveLength(2);
      expect(docs[0]).toEqual({
        title: 'Short note.',
        abstract_text: 'Short note.\nAdditional details on SIMD distance kernels.',
      });
      expect(docs[1].title).toBe('Vector clocks track causal ordering across distributed replicas.');
    });

    it('throws a clear error for malformed or non-array JSON', () => {
      expect(() => parseCorpusFile('bad.json', '{not valid')).toThrow(/Invalid JSON/);
      expect(() => parseCorpusFile('obj.json', '{"hello": "world"}')).toThrow(/must be an array/);
    });
  });

  describe('csv parsing (RFC-4180)', () => {
    it('parses quoted fields, escaped quotes, embedded newlines, and detected headers', () => {
      const csv = [
        'title,abstract,category',
        '"FlashAttention, v2","Fuses softmax inside ""SRAM"" tiles.\nReduces HBM I/O.",GPU',
        'SQ8,"Quantizes fp32 vectors to int8 with per-dim scale.",Quantization',
      ].join('\r\n');

      const docs = parseCorpusFile('papers.csv', csv);
      expect(docs).toEqual([
        {
          title: 'FlashAttention, v2',
          abstract_text: 'Fuses softmax inside "SRAM" tiles.\nReduces HBM I/O.',
          category: 'GPU',
        },
        {
          title: 'SQ8',
          abstract_text: 'Quantizes fp32 vectors to int8 with per-dim scale.',
          category: 'Quantization',
        },
      ]);
    });

    it('uses col 0 as title and remaining cols as text when no headers are detected', () => {
      const csv = [
        'Raft,Leader election with randomized timeouts,Consensus',
        'CRDT,"Converges via join-semilattice merge"',
      ].join('\n');

      const docs = parseCorpusFile('raw.csv', csv);
      expect(docs).toEqual([
        {
          title: 'Raft',
          abstract_text: 'Leader election with randomized timeouts Consensus',
        },
        {
          title: 'CRDT',
          abstract_text: 'Converges via join-semilattice merge',
        },
      ]);
    });
  });

  describe('txt and raw paste parsing', () => {
    it('splits by blank lines and caps derived titles at 80 characters', () => {
      const longSentence =
        'This is an intentionally very long opening sentence without a break before eighty characters so it must truncate cleanly on a word boundary.';
      const txt = [
        '\uFEFFShort Title\nFull paragraph continues on the next line.',
        '',
        'First concise sentence. Second sentence makes the whole line exceed eighty characters by quite a bit.',
        '',
        longSentence,
      ].join('\n');

      const docs = parseCorpusFile('notes.txt', txt);
      expect(docs).toHaveLength(3);
      expect(docs[0].title).toBe('Short Title');
      expect(docs[1].title).toBe('First concise sentence.');
      expect(docs[2].title.length).toBeLessThanOrEqual(80);
      expect(docs[2].title.endsWith('...')).toBe(true);
      expect(docs[2].abstract_text).toBe(longSentence);
    });

    it('handles empty input gracefully', () => {
      expect(parseCorpusFile('empty.txt', '   \n\n  ')).toEqual([]);
      expect(deriveTitle('   ')).toBe('Untitled note');
    });
  });

  describe('SAMPLE_CORPORA', () => {
    it('provides 2 realistic sample corpora with 12-16 entries each', () => {
      expect(SAMPLE_CORPORA).toHaveLength(2);
      expect(SAMPLE_CORPORA.map((c) => c.name)).toEqual([
        'Distributed Systems Engineering Notes',
        'LLM Inference & Quantization Notes',
      ]);

      for (const corpus of SAMPLE_CORPORA) {
        expect(corpus.docs.length).toBeGreaterThanOrEqual(12);
        expect(corpus.docs.length).toBeLessThanOrEqual(16);
        for (const doc of corpus.docs) {
          expect(doc.title.trim().length).toBeGreaterThan(0);
          expect(doc.abstract_text.trim().length).toBeGreaterThan(40);
        }
      }
    });
  });
});
