"""Follow-up analyses of issue #6, 2026-11-19 → 12-01: one subcommand per NOTES table (paired bootstrap CIs).

Run from the repo root:

    .venv/bin/python experiments/issue-6-delta-rule-memory/ci/followup_ci.py <subcommand> [args]

Subcommands (see ci/README.md): knn, whiten, sanity3, cloze, pq, pq-fixed, pq-wiring, pq-what, lora, lora-beta, lora-tbeta, lora-dtbeta, context, v2banks, v2q, length, exact-write, failures, context-failures, answerable, v2q-d, reader, lora-squad, reader2, reader2-b, slots, slots-mask, keys, sharpness.
Each prints exactly what its former single-file script (ci/<name>.py) printed.
"""
import argparse
import sys

sys.path.insert(0, "experiments/issue-6-delta-rule-memory")


def cmd_knn(argv):
    """Upper bound for V1: uncompressed key–value memory (2026-11-19).
    """
    import sys
    from pathlib import Path
    from analyze import load, bootstrap_diff
    D = Path(sys.argv[1] if len(sys.argv) > 1 else "runs/delta-rule/knn-upper/1.7b")
    B = Path("runs/delta-rule/eval-baselines")
    cb = load(D / "closed_book-N1.jsonl")
    ids = sorted(cb)
    em = lambda r: 100 * sum(r[i]["exact_match"] for i in ids) / len(ids)
    def ci(a, b):
        lo, hi = bootstrap_diff([a[i]["exact_match"] for i in ids], [b[i]["exact_match"] for i in ids], 10000, 20261111)
        return f"{em(a)-em(b):+.1f} [{lo:+.1f}, {hi:+.1f}]", lo
    print(f"closed-book {em(cb):.1f}; oracle passage {em(load(B/'oracle_passage-N1.jsonl')):.1f}")
    nstar = 0
    for n in (1, 4, 16, 64, 256, 1024):
        f = D / f"memory-knn-k4-N{n}.jsonl"
        if not f.exists(): continue
        mem, sh, cf = load(f), load(D / f"shuffled_memory-knn-k4-N{n}.jsonl"), load(D / f"counterfactual_memory-knn-k4-N{n}.jsonl")
        s_sh, lo1 = ci(mem, sh); s_cf, lo2 = ci(mem, cf); s_cb, _ = ci(mem, cb)
        valid = [i for i in ids if cf[i].get("cf_valid")]
        follow = 100 * sum(cf[i]["cf_follow_exact_match"] for i in valid) / len(valid)
        refs = []
        for name in (f"rag_bm25@1-N{n}", f"full_context-N{n}"):
            p = B / f"{name}.jsonl"
            if p.exists(): refs.append(f"{name.split('-')[0]} {em(load(p)):.1f}")
        if lo1 > 0 and lo2 > 0: nstar = n
        print(f"N={n:5d} mem {em(mem):5.1f} shuf {em(sh):5.1f} cf {em(cf):5.1f} follow {follow:4.1f} | "
              f"m-shuf {s_sh} | m-cf {s_cf} | m-closed {s_cb} | {'; '.join(refs)}")
    print("N* =", nstar)


def cmd_whiten(argv):
    """Whitening V1 keys: QA test (2026-11-19).
    """
    import sys
    from pathlib import Path
    from analyze import load, bootstrap_diff
    for c, d in (("W", "runs/delta-rule/whiten/1.7b/eval-W"), ("WB", "runs/delta-rule/whiten/1.7b/eval-WB")):
        D = Path(d)
        if not (D / "closed_book-N1.jsonl").exists(): continue
        cb = load(D / "closed_book-N1.jsonl"); ids = sorted(cb)
        em = lambda r: 100 * sum(r[i]["exact_match"] for i in ids) / len(ids)
        def ci(a, b):
            lo, hi = bootstrap_diff([a[i]["exact_match"] for i in ids], [b[i]["exact_match"] for i in ids], 10000, 20261111)
            return f"{em(a)-em(b):+.1f} [{lo:+.1f}, {hi:+.1f}]", lo
        nstar = 0
        print(f"{c}: closed-book {em(cb):.1f}")
        for n in (1, 4, 16, 64):
            f = D / f"memory-{c}-N{n}.jsonl"
            if not f.exists(): continue
            mem, sh, cf = load(f), load(D / f"shuffled_memory-{c}-N{n}.jsonl"), load(D / f"counterfactual_memory-{c}-N{n}.jsonl")
            a, l1 = ci(mem, sh); b, l2 = ci(mem, cf); cbs, _ = ci(mem, cb)
            if l1 > 0 and l2 > 0: nstar = n
            print(f"  N={n:3d} mem {em(mem):5.1f} shuf {em(sh):5.1f} cf {em(cf):5.1f} | m-shuf {a} | m-cf {b} | m-closed {cbs}")
        print(f"  N* = {nstar}")


def cmd_sanity3(argv):
    """Sanity check 4: QA-pair memory (2026-11-19).
    """
    import sys
    from pathlib import Path
    from analyze import load, bootstrap_diff
    for c in ("A", "B"):
        D = Path(f"runs/delta-rule/sanity3/eval-{c}")
        if not (D / "closed_book-N1.jsonl").exists(): continue
        cb = load(D / "closed_book-N1.jsonl"); ids = sorted(cb)
        em = lambda r, k="exact_match": 100 * sum(r[i][k] for i in ids) / len(ids)
        def ci(a, b):
            lo, hi = bootstrap_diff([a[i]["exact_match"] for i in ids], [b[i]["exact_match"] for i in ids], 10000, 20261111)
            return f"{em(a)-em(b):+.1f} [{lo:+.1f}, {hi:+.1f}]", lo
        print(f"{c}: closed-book {em(cb):.1f}")
        p = D / f"memory-{c}-N1.jsonl"
        if p.exists():
            m = load(p); s, _ = ci(m, cb); print(f"  passage memory N1 {em(m):.1f} | m-closed {s}")
        nstar = 0
        for n in (1, 4, 16, 64):
            f = D / f"qa_memory-{c}-N{n}.jsonl"
            if not f.exists(): continue
            mem, sh, cf = load(f), load(D / f"shuffled_qa_memory-{c}-N{n}.jsonl"), load(D / f"counterfactual_qa_memory-{c}-N{n}.jsonl")
            a, l1 = ci(mem, sh); b, l2 = ci(mem, cf); cbs, l3 = ci(mem, cb)
            if l1 > 0 and l2 > 0: nstar = n
            print(f"  N={n:3d} qa {em(mem):5.1f} shuf {em(sh):5.1f} cf {em(cf):5.1f} (follow {em(cf, 'cf_follow_exact_match'):.1f})"
                  f" | qa-shuf {a} | qa-cf {b} | qa-closed {cbs}")
        print(f"  N* = {nstar}")


def cmd_cloze(argv):
    """Sanity check 5: cloze (2026-11-20).
    """
    import json, sys
    from pathlib import Path
    from analyze import bootstrap_diff
    D = Path("runs/delta-rule/cloze/eval")
    L = lambda f: {r["question_id"]: r for r in map(json.loads, open(f))}
    none, orc = L(D / "none.jsonl"), L(D / "oracle.jsonl"); ids = sorted(none)
    rate = lambda d, k="hit": 100 * sum(d[i][k] for i in ids) / len(ids)
    print(f"items {len(ids)}  none {rate(none):.1f}  oracle {rate(orc):.1f}")
    def ci(a, b):
        lo, hi = bootstrap_diff([a[i]["hit"] for i in ids], [b[i]["hit"] for i in ids], 10000, 20261111)
        return f"{rate(a)-rate(b):+.1f} [{lo:+.1f}, {hi:+.1f}]", lo
    for c in ("A", "B", "WB", "K"):
        nstar = 0
        for n in (1, 4, 16, 64):
            f = D / f"{c}-memory-N{n}.jsonl"
            if not f.exists(): continue
            m, s, cf = L(f), L(D / f"{c}-shuffled-N{n}.jsonl"), L(D / f"{c}-counterfactual-N{n}.jsonl")
            a, l1 = ci(m, s); b, l2 = ci(m, cf); x, _ = ci(m, none)
            if l1 > 0 and l2 > 0: nstar = n
            print(f"{c:2s} N={n:3d} mem {rate(m):5.1f} shuf {rate(s):5.1f} cf {rate(cf):5.1f} (follow {rate(cf,'follow'):5.1f}) | m-shuf {a} | m-cf {b} | m-none {x}")
        print(f"{c} N* = {nstar}")


def cmd_pq(argv):
    """Sanity check 6: read with the passage's mean query (2026-11-23).
    """
    import sys
    from pathlib import Path
    from analyze import load, bootstrap_diff
    R = Path("runs/delta-rule/passage-query/1.7b")
    C = "passage_query_memory"
    cb = load(R / "eval-K/closed_book-N1.jsonl"); ids = sorted(cb)
    em = lambda r: 100 * sum(r[i]["exact_match"] for i in ids) / len(ids)
    def ci(a, b):
        lo, hi = bootstrap_diff([a[i]["exact_match"] for i in ids], [b[i]["exact_match"] for i in ids], 10000, 20261111)
        return f"{em(a)-em(b):+5.1f} [{lo:+.1f},{hi:+.1f}]", lo
    for c in ("K", "A", "B", "WB"):
        nstar = 0
        for n in (1, 4, 16, 64):
            t = c if c == "K" else f"{c}-N{n}"
            d = R / f"eval-{c}"
            m, s, f = (load(d / f"{p}{C}-{t}-N{n}.jsonl") for p in ("", "shuffled_", "counterfactual_"))
            a, l1 = ci(m, s); b, l2 = ci(m, f); k, l3 = ci(m, cb)
            fol = 100 * sum(f[i].get("cf_follow_exact_match", 0) for i in ids) / len(ids)
            if l1 > 0 and l2 > 0: nstar = n
            print(f"{c:2} N={n:2} mem {em(m):5.1f} shuf {em(s):5.1f} cf {em(f):5.1f} follow {fol:4.1f} | m-shuf {a} | m-cf {b} | m-closed {k}")
        print(f"{c} N* = {nstar}")


def cmd_pq_fixed(argv):
    """Sanity check 6, fixed-gate row (2026-11-23).
    """
    import sys
    from pathlib import Path
    from analyze import load, bootstrap_diff
    R = Path("runs/delta-rule/passage-query/1.7b")
    C = "passage_query_memory"
    cb = load(R / "eval-K/closed_book-N1.jsonl"); ids = sorted(cb)
    em = lambda r: 100 * sum(r[i]["exact_match"] for i in ids) / len(ids)
    def ci(a, b):
        lo, hi = bootstrap_diff([a[i]["exact_match"] for i in ids], [b[i]["exact_match"] for i in ids], 10000, 20261111)
        return f"{em(a)-em(b):+5.1f} [{lo:+.1f},{hi:+.1f}]"
    for c in ("A", "B", "WB"):
        for n in (1, 4, 16, 64):
            d = R / "fixed-g0.05"
            m, s, f = (load(d / f"{p}{C}-{c}-fixed-N{n}.jsonl") for p in ("", "shuffled_", "counterfactual_"))
            fol = 100 * sum(f[i]["cf_follow_exact_match"] for i in ids) / len(ids)
            print(f"{c:2} N={n:2} mem {em(m):5.1f} shuf {em(s):5.1f} cf {em(f):5.1f} follow {fol:3.1f} | m-shuf {ci(m,s)} | m-cf {ci(m,f)} | m-closed {ci(m,cb)}")


def cmd_pq_wiring(argv):
    """End-to-end wiring check of passage_query_memory in run_banks: during real generation,
every memory read (prompt pass and each decode step) must use row b's own passage mean query.
    """
    import sys, types, torch
    import run_banks as rb
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from memwmlm.models.delta_qwen import DeltaMemoryConfig, DeltaMemoryQwen
    from memwmlm.models.qwen import QwenChatPromptFormatter
    M, REV = "Qwen/Qwen3-1.7B", "70d244cc86ccca08cf5af4e1e306ecf908b1ad5e"
    tok = AutoTokenizer.from_pretrained(M, revision=REV, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(M, revision=REV, dtype=torch.bfloat16, local_files_only=True).cuda().eval()
    mem = DeltaMemoryQwen(model, DeltaMemoryConfig(beta=1.0, alpha=1.0, gate=0.2, center_keys=True))
    args = types.SimpleNamespace(write_batch_size=64, device="cuda", sink_prefix=True, batch_size=4, max_new_tokens=4, max_context_tokens=30000)
    rows = rb.read_jsonl(rb.Path("runs/delta-rule/banks-v2/eval.jsonl"))[:4]
    calib = rb.read_jsonl(rb.Path("runs/delta-rule/banks-v2/calibration.jsonl"))
    k, _, m = rb.encode_passages(mem, tok, [r["passage"] for r in calib[:256]], args); mem.calibrate_key_mean(k, m); del k
    expected = {i: q.clone() for i, q in rb.passage_read_queries(mem, tok, [r["passage"] for r in rows], args).items()}
    calls, orig = [], mem._read
    def spy(index, q):
        calls.append((index, q.shape[2], (q.float() - expected[index][:, :, None]).abs().max().item(),
                      # how different the passages' queries are from each other (row 0 vs 1)
                      (expected[index][0] - expected[index][1]).abs().max().item()))
        return orig(index, q)
    mem._read = spy
    class H:
        def write(self, s): print("REC", s.strip()[:160])
        def flush(self): pass
    rb.run_bank("passage_query_memory", 4, 0, rows, rows, calib, model, tok, QwenChatPromptFormatter(tok), mem, args, H())
    print("reads:", len(calls), "layers:", len({c[0] for c in calls}), "steps:", sorted({c[1] for c in calls}))
    print("max |used query - own passage mean query|:", max(c[2] for c in calls))
    print("passages differ (max |q0 - q1|, min over layers):", min(c[3] for c in calls))
    print("read_queries reset afterwards:", mem.read_queries is None)


def cmd_pq_what(argv):
    """What does a memory read return, for different read queries? Config A (centred keys), gate 1.
Queries: passage mean q (check 6), question's last prompt token q (normal memory),
q of the passage token right before the answer (best single 'same passage' query).
answer_rank: percentile of the answer tokens' values among the own passage's token values by
cosine to the read-out (0.5 = chance, 1 = the answer is what came back).
passage_top1 (N 4): read-out closest to the own passage's mean value (chance 0.25).
soft_answer_share: if the same query did a softmax over the stored keys, weight on answer tokens.
    """
    import sys, types, json, torch
    from torch.nn import functional as F
    import run_banks as rb
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from memwmlm.models.delta_qwen import DeltaMemoryConfig, DeltaMemoryQwen
    from memwmlm.models.qwen import QwenChatPromptFormatter
    M, REV = "Qwen/Qwen3-1.7B", "70d244cc86ccca08cf5af4e1e306ecf908b1ad5e"
    tok = AutoTokenizer.from_pretrained(M, revision=REV, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(M, revision=REV, dtype=torch.bfloat16, local_files_only=True).cuda().eval()
    mem = DeltaMemoryQwen(model, DeltaMemoryConfig(beta=1.0, alpha=1.0, gate=1.0, center_keys=True))
    fmt = QwenChatPromptFormatter(tok)
    args = types.SimpleNamespace(write_batch_size=64, device="cuda", sink_prefix=True)
    calib = rb.read_jsonl(rb.Path("runs/delta-rule/banks-v2/calibration.jsonl"))
    k, _, m = rb.encode_passages(mem, tok, [r["passage"] for r in calib[:256]], args); mem.calibrate_key_mean(k, m); del k
    rows = rb.read_jsonl(rb.Path("runs/delta-rule/banks-v2/eval.jsonl"))[:64]
    sink = tok.convert_tokens_to_ids("<|endoftext|>")
    G = mem.groups

    def encode(bank):
        seqs, ans, pre = [], [], []
        for r in bank:
            e = tok(r["passage"], add_special_tokens=False, return_offsets_mapping=True)
            a0, a1 = r["answer_span"]
            flags = [0] + [int(s < a1 and e_ > a0) for s, e_ in e["offset_mapping"]]
            seqs.append([sink] + e["input_ids"]); ans.append(flags); pre.append(flags.index(1) - 1)
        T = max(map(len, seqs))
        ids = torch.tensor([s + [tok.pad_token_id] * (T - len(s)) for s in seqs]).cuda()
        mask = torch.tensor([[1] * len(s) + [0] * (T - len(s)) for s in seqs]).cuda()
        A = torch.tensor([a + [0] * (T - len(a)) for a in ans]).cuda().bool()
        return ids, mask, A, pre

    @torch.no_grad()
    def run(n):
        acc = {}
        for b0 in range(0, len(rows), n):
            bank = rows[b0:b0 + n]
            ids, mask, A, pre = encode(bank)
            mem.capture_queries = True
            with mem.capturing() as cap:
                model(input_ids=ids, attention_mask=mask)
            mem.capture_queries = False
            keys, values, wm = mem.capture_passages(ids, mask)
            state = mem.build_state(keys[:, :, wm], values[:, :, wm], wm[wm])
            B, T = ids.shape
            pid = torch.arange(B).cuda()[:, None].expand(B, T).reshape(-1)[wm]
            aflag = A.reshape(-1)[wm]
            pq = mem.passage_queries(ids, mask)
            tok.padding_side = "left"
            pr = tok([fmt(rb.render_closed(r["question"])) for r in bank], return_tensors="pt", padding=True).to("cuda")
            mem.capture_queries = True
            with mem.capturing() as qcap:
                model(**pr)
            mem.capture_queries = False
            mem.state = state
            for li, layer in enumerate(mem.layer_indices):
                qs = {"passage_mean": pq[layer],
                      "question_last": qcap[layer].queries[0][:, :, -1].float(),
                      "before_answer": torch.stack([cap[layer].queries[0][b, :, pre[b]] for b in range(B)]).float()}
                v = values[li][:, wm].float()  # [Hkv, S, D]
                c = v.mean(1, keepdim=True)
                vn = F.normalize(v - c, dim=-1)
                kraw = keys[li][:, wm].float()
                pmean = torch.stack([vn[:, pid == b].mean(1) for b in range(B)], 1)  # [Hkv, B, D]
                for name, q in qs.items():
                    r = mem._read(layer, q[:, :, None, :])[:, 0]  # [B, H, D]
                    rn = F.normalize(r - c.repeat_interleave(G, 0)[None, :, 0], dim=-1)  # [B, H, D]
                    vh = vn.repeat_interleave(G, 0)  # [H, S, D]
                    sims = torch.einsum("bhd,hsd->bhs", rn, vh)
                    logits = torch.einsum("bhd,hsd->bhs", q, kraw.repeat_interleave(G, 0)) * mem.head_dim ** -0.5
                    w = logits.softmax(-1)
                    ranks, top1, share, share_p = [], [], [], []
                    for b in range(B):
                        own = pid == b
                        s_own = sims[b][:, own]  # [H, P]
                        a = aflag[own]
                        pct = (s_own[:, a][:, :, None] > s_own[:, ~a][:, None, :]).float().mean((1, 2))
                        ranks.append(pct)
                        top1.append((torch.einsum("hd,hbd->hb", rn[b], pmean.repeat_interleave(G, 0)).argmax(-1) == b).float())
                        share.append(w[b][:, own][:, a].sum(-1)); share_p.append(w[b][:, own].sum(-1))
                    d = acc.setdefault(name, {"answer_rank": [], "passage_top1": [], "soft_answer_share": [], "soft_own_passage_share": [], "answer_token_frac": []})
                    d["answer_rank"].append(torch.stack(ranks).mean().item())
                    d["passage_top1"].append(torch.stack(top1).mean().item())
                    d["soft_answer_share"].append(torch.stack(share).mean().item())
                    d["soft_own_passage_share"].append(torch.stack(share_p).mean().item())
                    d["answer_token_frac"].append(aflag.float().mean().item())
            mem.state = None
        return {k: {m: round(sum(x) / len(x), 3) for m, x in d.items()} for k, d in acc.items()}

    for n in (1, 4):
        print("N", n, json.dumps(run(n), indent=1))


def cmd_lora(argv):
    """V1-LoRA on small banks (2026-11-24).
    """
    import sys
    from pathlib import Path
    from analyze import load, bootstrap_diff
    R = Path("runs/delta-rule/lora-banks/1.7b")
    frozen = load(Path("runs/delta-rule/passage-query/1.7b/eval-K/closed_book-N1.jsonl")); ids = sorted(frozen)
    em = lambda r, k="exact_match": 100 * sum(r[i][k] for i in ids) / len(ids)
    def ci(a, b):
        lo, hi = bootstrap_diff([a[i]["exact_match"] for i in ids], [b[i]["exact_match"] for i in ids], 10000, 20261111)
        return f"{em(a)-em(b):+5.1f} [{lo:+.1f},{hi:+.1f}]", lo
    L = {c: {n: {k: load(R / f"eval-{c}/{k}-L-{c}-N{n}.jsonl") for k in ("memory", "shuffled_memory", "counterfactual_memory")} for n in (1, 4, 16, 64)} for c in ("none", "unrelated")}
    for c in ("none", "unrelated"):
        cb = load(R / f"eval-{c}/closed_book-N1.jsonl"); nstar = 0
        print(f"LoRA {c}: closed-book (LoRA on, no memory) {em(cb):.1f}, frozen {em(frozen):.1f}")
        for n in (1, 4, 16, 64):
            m, s, f = (L[c][n][k] for k in ("memory", "shuffled_memory", "counterfactual_memory"))
            a, l1 = ci(m, s); b, l2 = ci(m, f); k_, _ = ci(m, cb)
            if l1 > 0 and l2 > 0: nstar = n
            extra = f" | mem - controlLoRA mem {ci(m, L['unrelated'][n]['memory'])[0]}" if c == "none" else ""
            print(f"  N={n:2} mem {em(m):5.1f} shuf {em(s):5.1f} cf {em(f):5.1f} follow {em(f,'cf_follow_exact_match'):4.1f} | m-shuf {a} | m-cf {b} | m-closed {k_}{extra}")
        print(f"  N* = {nstar}")


def cmd_lora_beta(argv):
    """V1-LoRA + learned β, option 1 (2026-11-24).
    """
    import sys
    from pathlib import Path
    from analyze import load, bootstrap_diff
    R = Path("runs/delta-rule/lora-banks/1.7b")
    frozen = load(Path("runs/delta-rule/passage-query/1.7b/eval-K/closed_book-N1.jsonl")); ids = sorted(frozen)
    em = lambda r, k="exact_match": 100 * sum(r[i][k] for i in ids) / len(ids)
    def ci(a, b):
        lo, hi = bootstrap_diff([a[i]["exact_match"] for i in ids], [b[i]["exact_match"] for i in ids], 10000, 20261111)
        return f"{em(a)-em(b):+5.1f} [{lo:+.1f},{hi:+.1f}]", lo
    L = {c: {n: {k: load(R / f"eval-beta-{c}/{k}-Lb-{c}-N{n}.jsonl") for k in ("memory", "shuffled_memory", "counterfactual_memory")} for n in (1, 4, 16, 64)} for c in ("none", "unrelated")}
    for c in ("none", "unrelated"):
        cb = load(R / f"eval-beta-{c}/closed_book-N1.jsonl"); nstar = 0
        print(f"LoRA {c}: closed-book (LoRA on, no memory) {em(cb):.1f}, frozen {em(frozen):.1f}")
        for n in (1, 4, 16, 64):
            m, s, f = (L[c][n][k] for k in ("memory", "shuffled_memory", "counterfactual_memory"))
            a, l1 = ci(m, s); b, l2 = ci(m, f); k_, _ = ci(m, cb)
            if l1 > 0 and l2 > 0: nstar = n
            extra = f" | mem - controlLoRA mem {ci(m, L['unrelated'][n]['memory'])[0]}" if c == "none" else ""
            print(f"  N={n:2} mem {em(m):5.1f} shuf {em(s):5.1f} cf {em(f):5.1f} follow {em(f,'cf_follow_exact_match'):4.1f} | m-shuf {a} | m-cf {b} | m-closed {k_}{extra}")
        print(f"  N* = {nstar}")
    print("vs fixed-beta LoRA (memory):")
    F = {n: load(R / f"eval-none/memory-L-none-N{n}.jsonl") for n in (1, 4, 16, 64)}
    for n in (1, 4, 16, 64):
        print(f"  N={n:2} beta {em(L['none'][n]['memory']):5.1f} fixed {em(F[n]):5.1f} diff {ci(L['none'][n]['memory'], F[n])[0]}")


def cmd_lora_tbeta(argv):
    """V1-LoRA + per-token β, option 2 (2026-11-24).
    """
    import sys
    from pathlib import Path
    from analyze import load, bootstrap_diff
    R = Path("runs/delta-rule/lora-banks/1.7b")
    frozen = load(Path("runs/delta-rule/passage-query/1.7b/eval-K/closed_book-N1.jsonl")); ids = sorted(frozen)
    em = lambda r, k="exact_match": 100 * sum(r[i][k] for i in ids) / len(ids)
    def ci(a, b):
        lo, hi = bootstrap_diff([a[i]["exact_match"] for i in ids], [b[i]["exact_match"] for i in ids], 10000, 20261111)
        return f"{em(a)-em(b):+5.1f} [{lo:+.1f},{hi:+.1f}]", lo
    L = {c: {n: {k: load(R / f"eval-tbeta-{c}/{k}-Lt-{c}-N{n}.jsonl") for k in ("memory", "shuffled_memory", "counterfactual_memory")} for n in (1, 4, 16, 64)} for c in ("none", "unrelated")}
    for c in ("none", "unrelated"):
        cb = load(R / f"eval-tbeta-{c}/closed_book-N1.jsonl"); nstar = 0
        print(f"LoRA {c}: closed-book (LoRA on, no memory) {em(cb):.1f}, frozen {em(frozen):.1f}")
        for n in (1, 4, 16, 64):
            m, s, f = (L[c][n][k] for k in ("memory", "shuffled_memory", "counterfactual_memory"))
            a, l1 = ci(m, s); b, l2 = ci(m, f); k_, _ = ci(m, cb)
            if l1 > 0 and l2 > 0: nstar = n
            extra = f" | mem - controlLoRA mem {ci(m, L['unrelated'][n]['memory'])[0]}" if c == "none" else ""
            print(f"  N={n:2} mem {em(m):5.1f} shuf {em(s):5.1f} cf {em(f):5.1f} follow {em(f,'cf_follow_exact_match'):4.1f} | m-shuf {a} | m-cf {b} | m-closed {k_}{extra}")
        print(f"  N* = {nstar}")
    print("vs fixed-beta LoRA (memory):")
    F = {n: load(R / f"eval-none/memory-L-none-N{n}.jsonl") for n in (1, 4, 16, 64)}
    for n in (1, 4, 16, 64):
        print(f"  N={n:2} beta {em(L['none'][n]['memory']):5.1f} fixed {em(F[n]):5.1f} diff {ci(L['none'][n]['memory'], F[n])[0]}")
    print("vs option 1 (per-head beta):")
    O1 = {n: load(R / f"eval-beta-none/memory-Lb-none-N{n}.jsonl") for n in (1, 4, 16, 64)}
    for n in (1, 4, 16, 64):
        print(f"  N={n:2} token {em(L['none'][n]['memory']):5.1f} head {em(O1[n]):5.1f} diff {ci(L['none'][n]['memory'], O1[n])[0]}")


def cmd_lora_dtbeta(argv):
    """Per-token β + bigger memory (2026-11-24).
    """
    import sys
    from pathlib import Path
    from analyze import load, bootstrap_diff
    R = Path("runs/delta-rule/lora-banks/1.7b")
    frozen = load(Path("runs/delta-rule/passage-query/1.7b/eval-K/closed_book-N1.jsonl")); ids = sorted(frozen)
    em = lambda r, k="exact_match": 100 * sum(r[i][k] for i in ids) / len(ids)
    def ci(a, b):
        lo, hi = bootstrap_diff([a[i]["exact_match"] for i in ids], [b[i]["exact_match"] for i in ids], 10000, 20261111)
        return f"{em(a)-em(b):+5.1f} [{lo:+.1f},{hi:+.1f}]", lo
    L = {c: {n: {k: load(R / f"eval-dtbeta-{c}/{k}-Ld-{c}-N{n}.jsonl") for k in ("memory", "shuffled_memory", "counterfactual_memory")} for n in (1, 4, 16, 64)} for c in ("none", "unrelated")}
    for c in ("none", "unrelated"):
        cb = load(R / f"eval-dtbeta-{c}/closed_book-N1.jsonl"); nstar = 0
        print(f"LoRA {c}: closed-book (LoRA on, no memory) {em(cb):.1f}, frozen {em(frozen):.1f}")
        for n in (1, 4, 16, 64):
            m, s, f = (L[c][n][k] for k in ("memory", "shuffled_memory", "counterfactual_memory"))
            a, l1 = ci(m, s); b, l2 = ci(m, f); k_, _ = ci(m, cb)
            if l1 > 0 and l2 > 0: nstar = n
            extra = f" | mem - controlLoRA mem {ci(m, L['unrelated'][n]['memory'])[0]}" if c == "none" else ""
            print(f"  N={n:2} mem {em(m):5.1f} shuf {em(s):5.1f} cf {em(f):5.1f} follow {em(f,'cf_follow_exact_match'):4.1f} | m-shuf {a} | m-cf {b} | m-closed {k_}{extra}")
        print(f"  N* = {nstar}")
    print("vs option 2 (per-token beta, D 128):")
    O2 = {n: load(R / f"eval-tbeta-none/memory-Lt-none-N{n}.jsonl") for n in (1, 4, 16, 64)}
    for n in (1, 4, 16, 64):
        print(f"  N={n:2} D4096 {em(L['none'][n]['memory']):5.1f} D128 {em(O2[n]):5.1f} diff {ci(L['none'][n]['memory'], O2[n])[0]}")


def cmd_context(argv):
    """Passages in the context instead of memory (2026-11-24).
    """
    import sys
    from pathlib import Path
    from analyze import load, bootstrap_diff
    R = Path("runs/delta-rule/lora-banks/1.7b"); FB = Path("runs/delta-rule/eval-baselines")
    C = R / "context-tbeta"
    ids = sorted(load(FB / "closed_book-N1.jsonl"))
    em = lambda r, k="exact_match": 100 * sum(r[i][k] for i in ids) / len(ids)
    def ci(a, b):
        lo, hi = bootstrap_diff([a[i]["exact_match"] for i in ids], [b[i]["exact_match"] for i in ids], 10000, 20261111)
        return f"{em(a)-em(b):+5.1f} [{lo:+.1f},{hi:+.1f}]"
    rep = load(R / "context-frozen-repro/oracle_passage-N1.jsonl"); orig = load(FB / "oracle_passage-N1.jsonl")
    print("frozen oracle repro", em(rep), "orig", em(orig), "same preds", sum(rep[i]["prediction"] == orig[i]["prediction"] for i in ids))
    print("frozen closed", em(load(FB / "closed_book-N1.jsonl")), "| LoRA closed", em(load(C / "closed_book-N1.jsonl")))
    fo, lo_ = load(FB / "counterfactual_oracle-N1.jsonl"), load(C / "counterfactual_oracle-N1.jsonl")
    print("cf passage in context: frozen EM", em(fo), "follow", em(fo, "cf_follow_exact_match"), "| LoRA EM", em(lo_), "follow", em(lo_, "cf_follow_exact_match"))
    for n in (1, 4, 16, 64):
        fz = load(FB / ("oracle_passage-N1.jsonl" if n == 1 else f"full_context-N{n}.jsonl"))
        lc = load(C / f"full_context-N{n}.jsonl")
        m2 = load(R / f"eval-tbeta-none/memory-Lt-none-N{n}.jsonl"); m4 = load(R / f"eval-dtbeta-none/memory-Ld-none-N{n}.jsonl")
        m1 = load(R / f"eval-none/memory-L-none-N{n}.jsonl")
        print(f"N={n:2} ctx frozen {em(fz):5.1f} ctx LoRA {em(lc):5.1f} | mem fixed {em(m1):5.1f} opt2 {em(m2):5.1f} big {em(m4):5.1f}"
              f" | opt2 - ctxLoRA {ci(m2, lc)} | ctxLoRA - ctxfrozen {ci(lc, fz)}")


def cmd_v2banks(argv):
    """Variant 2 on small banks, step A (2026-11-25).
    """
    import sys
    from pathlib import Path
    from analyze import load, bootstrap_diff
    O = Path("runs/delta-rule/v2-banks")
    def em(r, k="exact_match"): return 100 * sum(x[k] for x in r.values()) / len(r)
    def ci(a, b):
        ids = sorted(a); lo, hi = bootstrap_diff([a[i]["exact_match"] for i in ids], [b[i]["exact_match"] for i in ids], 10000, 20261111)
        return em(a) - em(b), lo, hi
    for run in ("v2b", "d512", "d1024", "d2048", "d4096"):
        for suf in ("", "-lora"):
            d = O / (run + suf)
            if not (d / "counterfactual_memory-N64.jsonl").exists(): print(d, "missing"); continue
            cb = load(d / "closed_book-N1.jsonl"); nstar = 0; help_ = []
            print(f"{run+suf}: closed-book {em(cb):.1f}")
            for n in (1, 4, 16, 64):
                m, s, f = (load(d / f"{c}-N{n}.jsonl") for c in ("memory", "shuffled_memory", "counterfactual_memory"))
                a, b, c = ci(m, s), ci(m, f), ci(m, cb)
                if a[1] > 0 and b[1] > 0:
                    nstar = n
                    if c[1] > 0: help_.append(n)
                fmt = lambda t: f"{t[0]:+5.1f} [{t[1]:+.1f},{t[2]:+.1f}]"
                print(f"  N={n:2} mem {em(m):5.1f} shuf {em(s):5.1f} cf {em(f):5.1f} fol {em(f,'cf_follow_exact_match'):3.1f} | m-s {fmt(a)} | m-cf {fmt(b)} | m-closed {fmt(c)}")
            print(f"  retrieves up to N* = {nstar}; helps at {help_}")


def cmd_v2q(argv):
    """Variant 2 step B (2026-11-25).
    """
    import sys, json
    from pathlib import Path
    from analyze import load, bootstrap_diff
    O = Path("runs/delta-rule/v2q")
    def em(r, k="exact_match"): return 100 * sum(x[k] for x in r.values()) / len(r)
    def ci(a, b):
        ids = sorted(a); lo, hi = bootstrap_diff([a[i]["exact_match"] for i in ids], [b[i]["exact_match"] for i in ids], 10000, 20261111)
        return em(a) - em(b), lo, hi
    fmt = lambda t: f"{t[0]:+5.1f} [{t[1]:+.1f},{t[2]:+.1f}]"
    runs = {"none": ("eval-none", "B-none"), "unrelated": ("eval-unrelated", "B-unrelated"), "v1lora": ("eval-none-v1lora", "B-v1lora")}
    mem = {}
    for name, (d, tag) in runs.items():
        cb = load(O / d / "closed_book-N1.jsonl"); nstar = 0
        print(f"{name}: closed-book {em(cb):.1f}")
        for n in (1, 4, 16, 64):
            m, s, f = (load(O / d / f"{c}-{tag}-N{n}.jsonl") for c in ("memory", "shuffled_memory", "counterfactual_memory"))
            mem[name, n] = m
            a, b, c = ci(m, s), ci(m, f), ci(m, cb)
            if a[1] > 0 and b[1] > 0: nstar = n
            extra = f" | m-control {fmt(ci(m, mem['unrelated', n]))}" if name == "none" and ("unrelated", n) in mem else ""
            print(f"  N={n:2} mem {em(m):5.1f} shuf {em(s):5.1f} cf {em(f):5.1f} fol {em(f,'cf_follow_exact_match'):3.1f} | m-s {fmt(a)} | m-cf {fmt(b)} | m-closed {fmt(c)}{extra}")
        print(f"  N* = {nstar}")
    print("main vs control-model memory:")
    for n in (1, 4, 16, 64):
        print(f"  N={n:2} {fmt(ci(mem['none', n], mem['unrelated', n]))}")
    for c in ("none", "unrelated"):
        log = json.load(open(O / f"v2q-{c}.log.json"))
        print(c, "WikiText val", {k: v for k, v in log[-1].items() if k.startswith(("val_", "wrong_", "gate", "beta"))})


def cmd_length(argv):
    """Interference diagnostic, part 1 (README amendment 2026-11-26): N = 1 accuracy by passage length.

Run from the repo root. Quartiles of written passage tokens; EM per quartile for each condition, and
(memory - context) in the longest minus the shortest quartile with a bootstrap CI (resampling within quartiles).
    """
    import json
    import sys
    from pathlib import Path

    import numpy as np
    from transformers import AutoTokenizer

    from analyze import load  # noqa: E402

    R = Path("runs/delta-rule")
    L = R / "lora-banks/1.7b"
    rows = [json.loads(x) for x in open(R / "banks-v2/eval.jsonl")]
    tok = AutoTokenizer.from_pretrained("Qwen/Qwen3-1.7B", revision="70d244cc86ccca08cf5af4e1e306ecf908b1ad5e",
                                        local_files_only=True)
    length = {r["question_id"]: len(tok(r["passage"])["input_ids"]) for r in rows}
    runs = {
        "closed-book (frozen)": R / "passage-query/1.7b/eval-K/closed_book-N1.jsonl",
        "context, frozen": L / "context-frozen-repro/oracle_passage-N1.jsonl",
        "context, option-2 LoRA": L / "context-tbeta/oracle_passage-N1.jsonl",
        "memory D128 (option 2)": L / "eval-tbeta-none/memory-Lt-none-N1.jsonl",
        "memory D4096 (config B)": L / "eval-dtbeta-none/memory-Ld-none-N1.jsonl",
        "uncompressed softmax memory (frozen)": R / "knn-upper/1.7b/memory-knn-k4-N1.jsonl",
    }
    em = {k: {q: r["exact_match"] for q, r in load(p).items()} for k, p in runs.items()}
    ids = sorted(set.intersection(*(set(v) for v in em.values())))
    lens = np.array([length[i] for i in ids])
    edges = np.quantile(lens, [0.25, 0.5, 0.75])
    quart = np.digitize(lens, edges)  # 0..3
    print(f"{len(ids)} questions; written tokens: median {np.median(lens):.0f}, quartile edges {edges.tolist()}")
    for q in range(4):
        sel = lens[quart == q]
        print(f"  Q{q + 1}: {sel.min()}-{sel.max()} tokens, n = {len(sel)}")
    X = {k: np.array([em[k][i] for i in ids], dtype=float) for k in em}
    print(f"{'condition':40s}" + "".join(f"   Q{q + 1}" for q in range(4)))
    for k, x in X.items():
        print(f"{k:40s}" + "".join(f" {100 * x[quart == q].mean():5.1f}" for q in range(4)))

    rng = np.random.default_rng(20261111)
    first, last = np.where(quart == 0)[0], np.where(quart == 3)[0]


    def did(mem, ctx):
        """(mem - ctx) in Q4 minus (mem - ctx) in Q1, with a bootstrap CI."""
        d = X[mem] - X[ctx]
        point = d[last].mean() - d[first].mean()
        boots = [d[rng.choice(last, len(last))].mean() - d[rng.choice(first, len(first))].mean() for _ in range(10000)]
        lo, hi = np.percentile(boots, [2.5, 97.5])
        return f"{100 * point:+5.1f} [{100 * lo:+.1f}, {100 * hi:+.1f}]"


    print("(memory - context) longest minus shortest quartile:")
    for mem, ctx in [("memory D128 (option 2)", "context, option-2 LoRA"),
                     ("memory D4096 (config B)", "context, option-2 LoRA"),
                     ("uncompressed softmax memory (frozen)", "context, frozen")]:
        print(f"  {mem} vs {ctx}: {did(mem, ctx)}")


def cmd_exact_write(argv):
    """Interference diagnostic, part 2 (README amendment 2026-11-26): exact vs delta writes, same trained reader.

Run from the repo root after run_followup.sh exact-write.
    """
    import json
    import sys
    from pathlib import Path

    from analyze import bootstrap_diff, load  # noqa: E402

    R = Path("runs/delta-rule")
    L = R / "lora-banks/1.7b"
    O = R / "exact-write"
    DELTA = {"d128": (L / "eval-tbeta-none", "Lt-none"), "d4096": (L / "eval-dtbeta-none", "Ld-none")}
    CTX = {1: L / "context-tbeta/oracle_passage-N1.jsonl", 4: L / "context-tbeta/full_context-N4.jsonl",
           16: L / "context-tbeta/full_context-N16.jsonl"}


    def em(r, k="exact_match"):
        return 100 * sum(x[k] for x in r.values()) / len(r)


    def ci(a, b):
        ids = sorted(a)
        lo, hi = bootstrap_diff([a[i]["exact_match"] for i in ids], [b[i]["exact_match"] for i in ids], 10000, 20261111)
        return em(a) - em(b), lo, hi


    def fmt(t):
        return f"{t[0]:+5.1f} [{t[1]:+.1f}, {t[2]:+.1f}]"


    sel = json.load(open(O / "selected.json"))
    selfread = json.load(open(O / "selfread.json")) if (O / "selfread.json").exists() else {}
    print("calibration EM by lambda:", json.dumps(sel["calibration_em"]))
    for d, ns in (("d128", (1,)), ("d4096", (1, 4, 16))):
        ddir, dtag = DELTA[d]
        for n in ns:
            ctx = load(CTX[n])
            delta = {c: load(ddir / f"{c}-{dtag}-N{n}.jsonl") for c in ("memory", "shuffled_memory", "counterfactual_memory")}
            sr = selfread.get(f"{d}/N{n}/delta", {})
            print(f"\n{d} N={n}: context (option-2 LoRA) {em(ctx):.1f}")
            print(f"  delta       mem {em(delta['memory']):5.1f} shuf {em(delta['shuffled_memory']):5.1f} "
                  f"cf {em(delta['counterfactual_memory']):5.1f} fol {em(delta['counterfactual_memory'], 'cf_follow_exact_match'):4.1f}"
                  f" | self-read top1 {sr.get('top1', float('nan')):.2f} cos {sr.get('cos', float('nan')):.2f}")
            for w in ("exact", "exact_beta"):
                x = {c: load(O / f"eval-{d}" / f"{c}-{w}-N{n}.jsonl") for c in ("memory", "shuffled_memory", "counterfactual_memory")}
                gain = ci(x["memory"], delta["memory"])
                gap = em(ctx) - em(delta["memory"])
                sr = selfread.get(f"{d}/N{n}/{w}", {})
                print(f"  {w:11s} mem {em(x['memory']):5.1f} shuf {em(x['shuffled_memory']):5.1f} "
                      f"cf {em(x['counterfactual_memory']):5.1f} fol {em(x['counterfactual_memory'], 'cf_follow_exact_match'):4.1f}"
                      f" | λ {sel[d][w][f'N{n}']} | self-read top1 {sr.get('top1', float('nan')):.2f} cos {sr.get('cos', float('nan')):.2f}")
                print(f"              m-shuf {fmt(ci(x['memory'], x['shuffled_memory']))} | m-cf {fmt(ci(x['memory'], x['counterfactual_memory']))}"
                      f" | exact - delta {fmt(gain)} | share of gap to context closed {gain[0] / gap:+.0%}"
                      f" | m - context {fmt(ci(x['memory'], ctx))}")


def cmd_failures(argv):
    """Failure examples at N = 1 (maintainer request, 2026-11-27): context right, delta memory wrong.

Run from the repo root. Memory = option 2 (D 128, per-token beta LoRA); context = same LoRA with the passage
in context. Prints failure-type counts over all such questions and 10 random examples (seed 20261127) with
the D 4,096 delta and exact-write predictions and frozen closed-book for comparison.
    """
    import json
    import random
    import sys
    from pathlib import Path

    from analyze import load  # noqa: E402

    R = Path("runs/delta-rule")
    L = R / "lora-banks/1.7b"
    rows = {r["question_id"]: r for r in map(json.loads, open(R / "banks-v2/eval.jsonl"))}
    ctx = load(L / "context-tbeta/oracle_passage-N1.jsonl")
    mem = load(L / "eval-tbeta-none/memory-Lt-none-N1.jsonl")
    m4 = load(L / "eval-dtbeta-none/memory-Ld-none-N1.jsonl")
    ex = load(R / "exact-write/eval-d4096/memory-exact-N1.jsonl")
    cb = load(R / "passage-query/1.7b/eval-K/closed_book-N1.jsonl")

    fails = [q for q in mem if ctx[q]["exact_match"] == 1 and mem[q]["exact_match"] == 0]
    norm = lambda s: s.strip().lower()  # noqa: E731
    print(f"{len(fails)} of {len(mem)} questions: context right, D 128 memory wrong")
    print(f"  prediction is another string from the passage: {sum(norm(mem[q]['prediction']) in norm(rows[q]['passage']) for q in fails)}")
    print(f"  partial word overlap with gold (F1 > 0): {sum(mem[q]['f1'] > 0 for q in fails)}")
    print(f"  same as frozen closed-book answer: {sum(norm(mem[q]['prediction']) == norm(cb[q]['prediction']) for q in fails)}")
    print(f"  also wrong with D 4,096 delta: {sum(m4[q]['exact_match'] == 0 for q in fails)}; "
          f"with D 4,096 exact write: {sum(ex[q]['exact_match'] == 0 for q in fails)}")
    random.seed(20261127)
    for q in sorted(random.sample(fails, 10)):
        r = rows[q]
        s, e = r["answer_span"]
        print(json.dumps({"id": q, "question": r["question"], "passage": r["passage"], "answer_in_passage": r["passage"][s:e],
                          "context": ctx[q]["prediction"], "memory_d128": mem[q]["prediction"],
                          "memory_d4096": m4[q]["prediction"], "exact_d4096": ex[q]["prediction"],
                          "closed_book": cb[q]["prediction"]}, ensure_ascii=False))


def cmd_context_failures(argv):
    """Failure examples with the passage IN CONTEXT (maintainer request, 2026-11-27), N = 1.

Run from the repo root. Frozen Qwen3-1.7B with the oracle passage in the prompt; counts of failure types and
10 random failures (seed 20261127) with the gold aliases, F1, and for comparison the V1 LoRA in context,
V1 D 128 memory and frozen closed-book.
    """
    import json
    import random
    import sys
    from pathlib import Path

    from analyze import load  # noqa: E402

    R = Path("runs/delta-rule")
    L = R / "lora-banks/1.7b"
    rows = {r["question_id"]: r for r in map(json.loads, open(R / "banks-v2/eval.jsonl"))}
    ctx = load(L / "context-frozen-repro/oracle_passage-N1.jsonl")
    ctx_lora = load(L / "context-tbeta/oracle_passage-N1.jsonl")
    mem = load(L / "eval-tbeta-none/memory-Lt-none-N1.jsonl")
    cb = load(R / "passage-query/1.7b/eval-K/closed_book-N1.jsonl")

    fails = sorted(q for q in ctx if ctx[q]["exact_match"] == 0)
    norm = lambda s: s.strip().lower()  # noqa: E731
    print(f"{len(fails)} of {len(ctx)} questions wrong with the passage in context (frozen Qwen)")
    print(f"  partial word overlap with gold (F1 > 0): {sum(ctx[q]['f1'] > 0 for q in fails)}")
    print(f"  prediction is a string from the passage: {sum(norm(ctx[q]['prediction']) in norm(rows[q]['passage']) for q in fails)}")
    print(f"  same as closed-book answer: {sum(norm(ctx[q]['prediction']) == norm(cb[q]['prediction']) for q in fails)}")
    print(f"  also wrong with V1 LoRA in context: {sum(ctx_lora[q]['exact_match'] == 0 for q in fails)}; "
          f"right from V1 D 128 memory: {sum(mem[q]['exact_match'] == 1 for q in fails)}")
    random.seed(20261127)
    for q in sorted(random.sample(fails, 10)):
        r = rows[q]
        s, e = r["answer_span"]
        print(json.dumps({"id": q, "question": r["question"], "passage": r["passage"],
                          "answer_in_passage": r["passage"][s:e], "aliases": r["aliases"][:6],
                          "context": ctx[q]["prediction"], "f1": round(ctx[q]["f1"], 2),
                          "context_lora": ctx_lora[q]["prediction"], "memory_d128": mem[q]["prediction"],
                          "closed_book": cb[q]["prediction"]}, ensure_ascii=False))


def cmd_answerable(argv):
    """Answerable-subset re-analysis (README amendment 2026-11-30). Run from the repo root.

Subset = eval questions whose own passage is judged "yes" in data/passage_support.jsonl (Claude, blind to
predictions). Banks are unchanged: at N > 1 the memory/context still holds the bank's other passages.
EM (primary) and lenient EM (prediction contains an accepted alias or the passage's answer span as whole
words, after TriviaQA normalisation) on all questions and on the subset; paired bootstrap of memory -
context on the subset (10,000, seed 20261111).
    """
    import json
    import sys
    from collections import Counter
    from pathlib import Path

    sys.path.insert(0, "experiments/issue-5-qwen3-factual-knowledge")
    from analyze import bootstrap_diff, load  # noqa: E402
    from triviaqa import normalize_answer  # noqa: E402

    R = Path("runs/delta-rule")
    L = R / "lora-banks/1.7b"
    NS = (1, 4, 16, 64)
    rows = {r["question_id"]: r for r in map(json.loads, open(R / "banks-v2/eval.jsonl"))}
    judged = {j["question_id"]: j["label"] for j in map(json.loads, open("experiments/issue-6-delta-rule-memory/data/passage_support.jsonl"))}
    assert set(judged) == set(rows), "judgement must cover every eval question"
    print("judgement labels:", dict(Counter(judged.values())))
    subset = sorted(q for q, v in judged.items() if v == "yes")


    def ctx_frozen(n):
        return L / "context-frozen-repro/oracle_passage-N1.jsonl" if n == 1 else R / f"eval-baselines/full_context-N{n}.jsonl"


    def ctx_lora(n):
        return L / ("context-tbeta/oracle_passage-N1.jsonl" if n == 1 else f"context-tbeta/full_context-N{n}.jsonl")


    RUNS = {
        "closed-book, frozen": lambda n: R / "passage-query/1.7b/eval-K/closed_book-N1.jsonl",
        "closed-book, V1 LoRA": lambda n: L / "eval-tbeta-none/closed_book-N1.jsonl",
        "context, frozen": ctx_frozen,
        "context, V1 LoRA": ctx_lora,
        "V1 memory D128": lambda n: L / f"eval-tbeta-none/memory-Lt-none-N{n}.jsonl",
        "V1 shuffled D128": lambda n: L / f"eval-tbeta-none/shuffled_memory-Lt-none-N{n}.jsonl",
        "V1 memory D4096": lambda n: L / f"eval-dtbeta-none/memory-Ld-none-N{n}.jsonl",
        "V2 step B memory": lambda n: R / f"v2q/eval-none/memory-B-none-N{n}.jsonl",
        "softmax memory, frozen": lambda n: R / f"knn-upper/1.7b/memory-knn-k4-N{n}.jsonl",
    }


    def lenient(q, prediction):
        r = rows[q]
        s, e = r["answer_span"]
        p = f" {normalize_answer(prediction)} "
        return float(any(a and f" {a} " in p for a in [normalize_answer(x) for x in r["aliases"] + [r["passage"][s:e]]]))


    def score(path):
        res = load(path)
        return {q: (x["exact_match"], lenient(q, x["prediction"])) for q, x in res.items()}


    def pct(s, ids, k):
        return 100 * sum(s[q][k] for q in ids) / len(ids)


    cache = {(name, n): score(f(n)) for name, f in RUNS.items() for n in NS if f(n).exists()}
    print(f"all = {len(rows)} questions; answerable subset = {len(subset)}")
    print(f"{'condition':26s} N  | EM all  EM subset | lenient all  lenient subset")
    for name in RUNS:
        for n in NS:
            if (name, n) not in cache or (name.startswith("closed") and n > 1):
                continue
            s = cache[(name, n)]
            print(f"{name:26s} {n:2d} | {pct(s, rows, 0):6.1f} {pct(s, subset, 0):9.1f} | {pct(s, rows, 1):10.1f} {pct(s, subset, 1):14.1f}")

    print("\nmemory - context (same N; context frozen and V1 LoRA), answerable subset, EM and lenient [95% CI]:")
    for mem in ("V1 memory D128", "V2 step B memory", "softmax memory, frozen"):
        for ctx in ("context, frozen", "context, V1 LoRA"):
            for n in NS:
                if (mem, n) not in cache or (ctx, n) not in cache:
                    continue
                m, c = cache[(mem, n)], cache[(ctx, n)]
                out = []
                for k in (0, 1):
                    lo, hi = bootstrap_diff([m[q][k] for q in subset], [c[q][k] for q in subset], 10000, 20261111)
                    out.append(f"{pct(m, subset, k) - pct(c, subset, k):+5.1f} [{lo:+.1f}, {hi:+.1f}]")
                ratio = pct(m, subset, 0) / pct(c, subset, 0)
                full = pct(m, rows, 0) / pct(c, rows, 0)
                print(f"  {mem:24s} vs {ctx:17s} N={n:2d}: EM {out[0]} | lenient {out[1]} | "
                      f"memory/context EM {ratio:.0%} (all questions {full:.0%})")


def cmd_v2q_d(argv):
    """Variant 2 step B with bigger keys (README amendment 2026-11-26): per-width criteria and width vs d 128.

Usage (from the repo root): python experiments/issue-6-delta-rule-memory/ci/followup_ci.py v2q-d [d ...]   (default 1024 4096)
    """
    import json
    import sys
    from pathlib import Path

    from analyze import bootstrap_diff, load  # noqa: E402

    O = Path("runs/delta-rule/v2q")
    NS = (1, 4, 16, 64)


    def em(r, k="exact_match"):
        return 100 * sum(x[k] for x in r.values()) / len(r)


    def ci(a, b):
        ids = sorted(a)
        lo, hi = bootstrap_diff([a[i]["exact_match"] for i in ids], [b[i]["exact_match"] for i in ids], 10000, 20261111)
        return em(a) - em(b), lo, hi


    def fmt(t):
        return f"{t[0]:+5.1f} [{t[1]:+.1f},{t[2]:+.1f}]"


    def run(d, c, cond, n):
        if d == 128:
            return load(O / f"eval-{c}" / f"{cond}-B-{c}-N{n}.jsonl")
        return load(O / f"d{d}" / f"eval-{c}" / f"{cond}-Bd{d}-{c}-N{n}.jsonl")


    def closed(d, c):
        return load((O / f"eval-{c}" if d == 128 else O / f"d{d}" / f"eval-{c}") / "closed_book-N1.jsonl")


    widths = [int(x) for x in argv] or [1024, 4096]
    plain = load(Path("runs/delta-rule/passage-query/1.7b/eval-K/closed_book-N1.jsonl"))
    print(f"plain Qwen closed-book {em(plain):.1f}")
    for d in widths:
        cb = closed(d, "none")
        print(f"d {d}: closed-book (same model) {em(cb):.1f}, control model {em(closed(d, 'unrelated')):.1f}")
        nstar, works, helps, wider = 0, [], [], []
        for n in NS:
            m, s, f = (run(d, "none", k, n) for k in ("memory", "shuffled_memory", "counterfactual_memory"))
            ctrl, base = run(d, "unrelated", "memory", n), run(128, "none", "memory", n)
            a, b, k_, w, v, p = ci(m, s), ci(m, f), ci(m, cb), ci(m, ctrl), ci(m, base), ci(m, plain)
            retrieves = a[1] > 0 and b[1] > 0
            nstar = n if retrieves else nstar
            works += [n] if retrieves and w[1] > 0 else []
            helps += [n] if retrieves and w[1] > 0 and k_[1] > 0 else []
            wider += [n] if v[1] > 0 else []
            print(f"  N={n:2} mem {em(m):5.1f} shuf {em(s):5.1f} cf {em(f):5.1f} fol {em(f, 'cf_follow_exact_match'):4.1f} "
                  f"ctrl {em(ctrl):5.1f} | m-s {fmt(a)} | m-cf {fmt(b)} | m-closed {fmt(k_)} | m-ctrl {fmt(w)} "
                  f"| m-d128 {fmt(v)} | m-plainQwen {fmt(p)}")
        print(f"  N* = {nstar}; works at {works}; helps at {helps}; beats d 128 at {wider}")
        for c in ("none", "unrelated"):
            log = json.load(open(O / f"d{d}" / f"v2q-{c}.log.json"))
            print(f"  {c} WikiText val", {k: v for k, v in log[-1].items() if k.startswith(("val_", "wrong_", "gate", "beta"))})


def cmd_reader(argv):
    """Variant R (README amendment 2026-11-30): SQuAD-trained reader network vs the V1 option-2 LoRA reader.

Run from the repo root after run_followup.sh reader.
    """
    import json
    import sys
    from pathlib import Path

    from analyze import bootstrap_diff, load  # noqa: E402

    R = Path("runs/delta-rule")
    O = R / "reader/eval"
    V1 = R / "lora-banks/1.7b/eval-tbeta-none"
    V2 = R / "v2q/eval-none"
    yes = {j["question_id"] for j in map(json.loads, open("experiments/issue-6-delta-rule-memory/data/passage_support.jsonl"))
           if j["label"] == "yes"}


    def em(r, ids=None, k="exact_match"):
        ids = sorted(r) if ids is None else ids
        return 100 * sum(r[i][k] for i in ids) / len(ids)


    def ci(a, b, ids=None):
        ids = sorted(a) if ids is None else sorted(ids)
        lo, hi = bootstrap_diff([a[i]["exact_match"] for i in ids], [b[i]["exact_match"] for i in ids], 10000, 20261111)
        return f"{em(a, ids) - em(b, ids):+5.1f} [{lo:+.1f}, {hi:+.1f}]"


    plain = load(R / "passage-query/1.7b/eval-K/closed_book-N1.jsonl")
    own_cb = load(O / "closed_book-N1.jsonl")
    print(f"closed-book: plain Qwen {em(plain):.1f}, with reader installed (empty memory) {em(own_cb):.1f}")
    log = json.load(open(R / "reader/reader-squad.log.json"))
    print("selected checkpoint:", [r for r in log if r.get("selected")][-1])
    for n in (1, 4, 16, 64):
        m, s, f = (load(O / f"{c}-R-N{n}.jsonl") for c in ("memory", "shuffled_memory", "counterfactual_memory"))
        v1 = load(V1 / f"memory-Lt-none-N{n}.jsonl")
        v2 = load(V2 / f"memory-B-none-N{n}.jsonl")
        print(f"N={n:2}: mem {em(m):5.1f} shuf {em(s):5.1f} cf {em(f):5.1f} (follow {em(f, k='cf_follow_exact_match'):.1f}) | "
              f"m-shuf {ci(m, s)} | m-cf {ci(m, f)} | m-plainQwen {ci(m, plain)}")
        print(f"       vs V1 LoRA reader ({em(v1):.1f}) {ci(m, v1)} | vs V2 step B ({em(v2):.1f}) {ci(m, v2)} | "
              f"answerable subset: mem {em(m, sorted(yes)):.1f} vs V1 {em(v1, sorted(yes)):.1f} {ci(m, v1, yes)}")


def cmd_lora_squad(argv):
    """Control (README amendment 2026-11-30): option-2 recipe trained on SQuAD vs on TriviaQA.

Run from the repo root after run_followup.sh lora-squad.
    """
    import json
    import sys
    from pathlib import Path

    from analyze import bootstrap_diff, load  # noqa: E402

    R = Path("runs/delta-rule")
    O = R / "lora-squad/eval"
    V1 = R / "lora-banks/1.7b/eval-tbeta-none"
    V2 = R / "v2q/eval-none"
    yes = {j["question_id"] for j in map(json.loads, open("experiments/issue-6-delta-rule-memory/data/passage_support.jsonl"))
           if j["label"] == "yes"}


    def em(r, ids=None, k="exact_match"):
        ids = sorted(r) if ids is None else ids
        return 100 * sum(r[i][k] for i in ids) / len(ids)


    def ci(a, b, ids=None):
        ids = sorted(a) if ids is None else sorted(ids)
        lo, hi = bootstrap_diff([a[i]["exact_match"] for i in ids], [b[i]["exact_match"] for i in ids], 10000, 20261111)
        return f"{em(a, ids) - em(b, ids):+5.1f} [{lo:+.1f}, {hi:+.1f}]"


    plain = load(R / "passage-query/1.7b/eval-K/closed_book-N1.jsonl")
    own_cb = load(O / "closed_book-N1.jsonl")
    print(f"closed-book: plain Qwen {em(plain):.1f}, SQuAD LoRA, no memory {em(own_cb):.1f}")
    log = json.load(open(R / "lora-squad/lora-tbeta-squad.log.json"))
    print("validation:", *[{k: r[k] for k in r if k.startswith(("step", "val_", "wrong_"))} for r in log], sep="\n  ")
    for n in (1, 4, 16, 64):
        m, s, f = (load(O / f"{c}-Ls-N{n}.jsonl") for c in ("memory", "shuffled_memory", "counterfactual_memory"))
        v1 = load(V1 / f"memory-Lt-none-N{n}.jsonl")
        v2 = load(V2 / f"memory-B-none-N{n}.jsonl")
        print(f"N={n:2}: mem {em(m):5.1f} shuf {em(s):5.1f} cf {em(f):5.1f} (follow {em(f, k='cf_follow_exact_match'):.1f}) | "
              f"m-shuf {ci(m, s)} | m-cf {ci(m, f)} | m-plainQwen {ci(m, plain)}")
        print(f"       vs V1 LoRA reader ({em(v1):.1f}) {ci(m, v1)} | vs V2 step B ({em(v2):.1f}) {ci(m, v2)} | "
              f"answerable subset: mem {em(m, sorted(yes)):.1f} vs V1 {em(v1, sorted(yes)):.1f} {ci(m, v1, yes)}")


def cmd_reader2(argv):
    """Reader v2 (README amendment 2026-11-30): QueryReader vs the SQuAD-trained LoRA control, and lambda 0.1 vs 0.

Run from the repo root after run_followup.sh reader2.
    """
    import json
    import sys
    from pathlib import Path

    from analyze import bootstrap_diff, load  # noqa: E402

    R = Path("runs/delta-rule")
    O = R / "reader2"
    CTRL = R / "lora-squad/eval"
    V1 = R / "lora-banks/1.7b/eval-tbeta-none"
    yes = {j["question_id"] for j in map(json.loads, open("experiments/issue-6-delta-rule-memory/data/passage_support.jsonl"))
           if j["label"] == "yes"}


    def em(r, ids=None, k="exact_match"):
        ids = sorted(r) if ids is None else ids
        return 100 * sum(r[i][k] for i in ids) / len(ids)


    def ci(a, b, ids=None):
        ids = sorted(a) if ids is None else sorted(ids)
        lo, hi = bootstrap_diff([a[i]["exact_match"] for i in ids], [b[i]["exact_match"] for i in ids], 10000, 20261111)
        return f"{em(a, ids) - em(b, ids):+5.1f} [{lo:+.1f}, {hi:+.1f}]"


    plain = load(R / "passage-query/1.7b/eval-K/closed_book-N1.jsonl")
    print(f"plain Qwen closed-book {em(plain):.1f}")
    for name in ("ret", "noret"):
        ev = O / f"eval-{name}"
        print(f"\n=== reader v2, {name} === closed-book (reader installed, no memory) {em(load(ev / 'closed_book-N1.jsonl')):.1f}")
        log = json.load(open(O / f"reader2-{name}.log.json"))
        print("validation:", *[{k: r[k] for k in r if k.startswith(("step", "val_", "wrong_", "gate", "beta_mean"))}
                               for r in log[:: 2] + log[-1:]], sep="\n  ")
        for n in (1, 4, 16, 64):
            m, s, f = (load(ev / f"{c}-R2{name}-N{n}.jsonl") for c in ("memory", "shuffled_memory", "counterfactual_memory"))
            ctrl = load(CTRL / f"memory-Ls-N{n}.jsonl")
            v1 = load(V1 / f"memory-Lt-none-N{n}.jsonl")
            print(f"N={n:2}: mem {em(m):5.1f} shuf {em(s):5.1f} cf {em(f):5.1f} (follow {em(f, k='cf_follow_exact_match'):.1f}) | "
                  f"m-shuf {ci(m, s)} | m-cf {ci(m, f)} | m-plainQwen {ci(m, plain)}")
            print(f"       vs SQuAD LoRA control ({em(ctrl):.1f}) {ci(m, ctrl)} | vs option 2 ({em(v1):.1f}) {ci(m, v1)} | "
                  f"answerable: {em(m, sorted(yes)):.1f} vs control {em(ctrl, sorted(yes)):.1f} {ci(m, ctrl, yes)}")
    print("\n=== retrieval loss: lambda 0.1 - lambda 0 ===")
    for n in (1, 4, 16, 64):
        a = load(O / f"eval-ret/memory-R2ret-N{n}.jsonl")
        b = load(O / f"eval-noret/memory-R2noret-N{n}.jsonl")
        print(f"N={n:2}: {ci(a, b)}")


def cmd_reader2_b(argv):
    """Reader v2 with the bigger memory (README amendment 2026-11-30, config B) vs reader v2 D 128, plain Qwen and
option 2 + DPFP (TriviaQA-trained). Run from the repo root after run_followup.sh reader2-b.
    """
    import json
    import sys
    from pathlib import Path

    from analyze import bootstrap_diff, load  # noqa: E402

    R = Path("runs/delta-rule")
    EV = R / "reader2-b/eval-ret"
    V2A = R / "reader2/eval-ret"
    OPT2B = R / "lora-banks/1.7b/eval-dtbeta-none"


    def em(r, k="exact_match"):
        return 100 * sum(x[k] for x in r.values()) / len(r)


    def ci(a, b):
        ids = sorted(a)
        lo, hi = bootstrap_diff([a[i]["exact_match"] for i in ids], [b[i]["exact_match"] for i in ids], 10000, 20261111)
        return f"{em(a) - em(b):+5.1f} [{lo:+.1f}, {hi:+.1f}]"


    plain = load(R / "passage-query/1.7b/eval-K/closed_book-N1.jsonl")
    print(f"plain Qwen {em(plain):.1f}; reader v2-B, no memory {em(load(EV / 'closed_book-N1.jsonl')):.1f}")
    for n in (1, 4, 16, 64):
        m, s, f = (load(EV / f"{c}-R2Bret-N{n}.jsonl") for c in ("memory", "shuffled_memory", "counterfactual_memory"))
        a = load(V2A / f"memory-R2ret-N{n}.jsonl")
        o = load(OPT2B / f"memory-Ld-none-N{n}.jsonl")
        print(f"N={n:2}: mem {em(m):5.1f} shuf {em(s):5.1f} cf {em(f):5.1f} (follow {em(f, 'cf_follow_exact_match'):.1f}) | "
              f"m-shuf {ci(m, s)} | m-cf {ci(m, f)} | m-plainQwen {ci(m, plain)}")
        print(f"       vs v2 D128 ({em(a):.1f}) {ci(m, a)} | vs option 2 + DPFP ({em(o):.1f}) {ci(m, o)}")


def cmd_slots(argv):
    """Slotted memory with learned routing (README amendments 2026-12-01) vs reader v2 with D 4,096 (same memory
size), reader v2 D 128 and plain Qwen; slot accuracy per N. Run from the repo root after run_followup.sh slots.
    """
    import json
    import sys
    from pathlib import Path

    from analyze import bootstrap_diff, load  # noqa: E402

    R = Path("runs/delta-rule")
    EV = R / "slots/eval"
    B = R / "reader2-b/eval-ret"
    A = R / "reader2/eval-ret"


    def em(r, k="exact_match"):
        return 100 * sum(x[k] for x in r.values()) / len(r)


    def ci(a, b):
        ids = sorted(a)
        lo, hi = bootstrap_diff([a[i]["exact_match"] for i in ids], [b[i]["exact_match"] for i in ids], 10000, 20261111)
        return f"{em(a) - em(b):+5.1f} [{lo:+.1f}, {hi:+.1f}]"


    plain = load(R / "passage-query/1.7b/eval-K/closed_book-N1.jsonl")
    print(f"plain Qwen {em(plain):.1f}; slotted, no memory {em(load(EV / 'closed_book-N1.jsonl')):.1f}")
    log = json.load(open(R / "slots/slots16.log.json"))
    print("validation:", *[{k: r[k] for k in r if k.startswith(("step", "val_", "slot"))} for r in log], sep="\n  ")
    for n in (1, 4, 16, 64):
        m, s, f = (load(EV / f"{c}-S16-N{n}.jsonl") for c in ("memory", "shuffled_memory", "counterfactual_memory"))
        b, a = load(B / f"memory-R2Bret-N{n}.jsonl"), load(A / f"memory-R2ret-N{n}.jsonl")
        hits = [r["slot_hit"] for r in m.values() if "slot_hit" in r]
        hit_rows = [i for i in m if m[i].get("slot_hit") == 1]
        em_hit = 100 * sum(m[i]["exact_match"] for i in hit_rows) / max(len(hit_rows), 1)
        em_miss = 100 * sum(m[i]["exact_match"] for i in m if m[i].get("slot_hit") == 0) / max(len(m) - len(hit_rows), 1)
        print(f"N={n:2}: mem {em(m):5.1f} shuf {em(s):5.1f} cf {em(f):5.1f} (follow {em(f, 'cf_follow_exact_match'):.1f}) | "
              f"m-shuf {ci(m, s)} | m-cf {ci(m, f)} | m-plainQwen {ci(m, plain)}")
        print(f"       vs v2 D 4,096 ({em(b):.1f}) {ci(m, b)} | vs v2 D 128 ({em(a):.1f}) {ci(m, a)} | "
              f"slot accuracy {100 * sum(hits) / len(hits):.1f}% (EM when hit {em_hit:.1f}, when missed {em_miss:.1f})")


def cmd_slots_mask(argv):
    """Empty-slot mask at read (README amendment 2026-12-01) vs unmasked slotted memory, reader v2 D 4,096 and plain Qwen.
Run from the repo root after run_followup.sh slots-mask.
    """
    import json
    import sys
    from pathlib import Path

    from analyze import bootstrap_diff, load  # noqa: E402

    R = Path("runs/delta-rule")
    EV = R / "slots/eval-mask"
    U = R / "slots/eval"
    B = R / "reader2-b/eval-ret"
    A = R / "reader2/eval-ret"


    def em(r, k="exact_match"):
        return 100 * sum(x[k] for x in r.values()) / len(r)


    def ci(a, b):
        ids = sorted(a)
        lo, hi = bootstrap_diff([a[i]["exact_match"] for i in ids], [b[i]["exact_match"] for i in ids], 10000, 20261111)
        return f"{em(a) - em(b):+5.1f} [{lo:+.1f}, {hi:+.1f}]"


    plain = load(R / "passage-query/1.7b/eval-K/closed_book-N1.jsonl")
    print(f"plain Qwen {em(plain):.1f}")


    for n in (1, 4, 16, 64):
        m, s, f = (load(EV / f"{c}-S16m-N{n}.jsonl") for c in ("memory", "shuffled_memory", "counterfactual_memory"))
        b, a = load(B / f"memory-R2Bret-N{n}.jsonl"), load(A / f"memory-R2ret-N{n}.jsonl")
        u = load(U / f"memory-S16-N{n}.jsonl")
        hits = [r["slot_hit"] for r in m.values() if "slot_hit" in r]
        hit_rows = [i for i in m if m[i].get("slot_hit") == 1]
        em_hit = 100 * sum(m[i]["exact_match"] for i in hit_rows) / max(len(hit_rows), 1)
        em_miss = 100 * sum(m[i]["exact_match"] for i in m if m[i].get("slot_hit") == 0) / max(len(m) - len(hit_rows), 1)
        print(f"N={n:2}: mem {em(m):5.1f} shuf {em(s):5.1f} cf {em(f):5.1f} (follow {em(f, 'cf_follow_exact_match'):.1f}) | "
              f"m-shuf {ci(m, s)} | m-cf {ci(m, f)} | m-plainQwen {ci(m, plain)}")
        print(f"       vs v2 D 4,096 ({em(b):.1f}) {ci(m, b)} | vs unmasked ({em(u):.1f}) {ci(m, u)} | "
              f"slot accuracy {100 * sum(hits) / len(hits):.1f}% (EM when hit {em_hit:.1f}, when missed {em_miss:.1f})")


def cmd_keys(argv):
    """Keys built for the linear read (README amendment 2026-12-01): run 1 key shift (KS), run 2 learned key writer
(KW) vs the masked slotted memory (S16m) and plain Qwen. Run from the repo root after run_followup.sh keys.
    """
    import sys
    from pathlib import Path

    from analyze import bootstrap_diff, load  # noqa: E402

    R = Path("runs/delta-rule")
    BASE = R / "slots/eval-mask"
    RUNS = {"KS": R / "keys/eval-shift", "KW": R / "keys/eval-writer"}


    def em(r, k="exact_match"):
        return 100 * sum(x[k] for x in r.values()) / len(r)


    def ci(a, b):
        ids = sorted(a)
        lo, hi = bootstrap_diff([a[i]["exact_match"] for i in ids], [b[i]["exact_match"] for i in ids], 10000, 20261111)
        return f"{em(a) - em(b):+5.1f} [{lo:+.1f}, {hi:+.1f}]"


    plain = load(R / "passage-query/1.7b/eval-K/closed_book-N1.jsonl")
    print(f"plain Qwen {em(plain):.1f}")
    for n in (1, 4, 16, 64):
        base = load(BASE / f"memory-S16m-N{n}.jsonl")
        mem = {}
        for tag, d in RUNS.items():
            m, s, f = (load(d / f"{c}-{tag}-N{n}.jsonl") for c in ("memory", "shuffled_memory", "counterfactual_memory"))
            mem[tag] = m
            hits = [r["slot_hit"] for r in m.values() if "slot_hit" in r]
            print(f"N={n:2} {tag}: mem {em(m):5.1f} shuf {em(s):5.1f} cf {em(f):5.1f} "
                  f"(follow {em(f, 'cf_follow_exact_match'):.1f}) | vs S16m ({em(base):.1f}) {ci(m, base)} | "
                  f"m-shuf {ci(m, s)} | m-plain {ci(m, plain)} | slot acc {100 * sum(hits) / len(hits):.1f}%")
        print(f"N={n:2} KW - KS: {ci(mem['KW'], mem['KS'])}")


def cmd_sharpness(argv):
    """Sharpness diagnostic at N 1 (README amendment 2026-12-01). Run from the repo root after run_followup.sh sharpness.
    """
    import sys
    from pathlib import Path

    from analyze import bootstrap_diff, load  # noqa: E402

    R = Path("runs/delta-rule")
    O = R / "sharpness"
    TAGS = ["A", "B", "C", "D3", "D10", "D30", "D100", "E1", "E2", "E4", "E16", "E64"]
    arms = {t: load(O / f"memory-{t}-N1.jsonl") for t in TAGS}
    slots = load(R / "slots/eval-mask/memory-S16m-N1.jsonl")


    def em(r):
        return 100 * sum(x["exact_match"] for x in r.values()) / len(r)


    def ci(a, b):
        ids = sorted(a)
        lo, hi = bootstrap_diff([a[i]["exact_match"] for i in ids], [b[i]["exact_match"] for i in ids], 10000, 20261111)
        return f"{em(a) - em(b):+5.1f} [{lo:+.1f}, {hi:+.1f}]"


    for t in TAGS:
        print(f"{t:5} {em(arms[t]):5.1f} | vs A {ci(arms[t], arms['A'])} | vs slotted+mask (57.5) {ci(arms[t], slots)}")
    print("positions A-B:", ci(arms["A"], arms["B"]), "| key lengths B-C:", ci(arms["B"], arms["C"]))
    best = max(["E2", "E4", "E16", "E64"], key=lambda t: em(arms[t]))
    print(f"sharpness best E ({best}) - E1:", ci(arms[best], arms["E1"]), f"| E2 - best E ({best}):", ci(arms["E2"], arms[best]))


COMMANDS = {"knn": cmd_knn, "whiten": cmd_whiten, "sanity3": cmd_sanity3, "cloze": cmd_cloze, "pq": cmd_pq, "pq-fixed": cmd_pq_fixed, "pq-wiring": cmd_pq_wiring, "pq-what": cmd_pq_what, "lora": cmd_lora, "lora-beta": cmd_lora_beta, "lora-tbeta": cmd_lora_tbeta, "lora-dtbeta": cmd_lora_dtbeta, "context": cmd_context, "v2banks": cmd_v2banks, "v2q": cmd_v2q, "length": cmd_length, "exact-write": cmd_exact_write, "failures": cmd_failures, "context-failures": cmd_context_failures, "answerable": cmd_answerable, "v2q-d": cmd_v2q_d, "reader": cmd_reader, "lora-squad": cmd_lora_squad, "reader2": cmd_reader2, "reader2-b": cmd_reader2_b, "slots": cmd_slots, "slots-mask": cmd_slots_mask, "keys": cmd_keys, "sharpness": cmd_sharpness}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=COMMANDS)
    parser.add_argument("args", nargs="*", help="v2q-d: key widths (default 1024 4096); knn: run directory")
    ns = parser.parse_args()
    sys.argv = [f"followup_ci.py {ns.command}"] + ns.args  # scripts that read sys.argv (knn) see their own args
    COMMANDS[ns.command](ns.args)


if __name__ == "__main__":
    main()
