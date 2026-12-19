"""Question-driven repeated reads. No domain names, gold labels or group rules."""
from __future__ import annotations

from store import validate_route


def iterative_search(backend, question, facts, episodes, budget, top_k=4, max_steps=6,
                     batch_size=4, mode="semantic"):
    from neural import SEARCH
    selected, selected_episodes, observations = {}, {}, []
    attempted, queries, trace = set(), set(), []
    spent, status = 0, "step_limit"
    source_ids, read_keys = set(), set()

    def final_cost(extra_facts=(), extra_episodes=()):
        rows = list(selected.values()) + list(extra_facts)
        texts = list(selected_episodes.items()) + list(extra_episodes)
        # A prospective final answer read is reserved before each intermediate read.
        return backend.build(question, rows, texts, 10**12)[2]["read_tokens"]

    for step in range(max_steps):
        content = {"mode": mode, "question": question, "observations": observations,
                   "attempted_addresses": [list(k) for k in sorted(attempted)],
                   "remaining_evidence_tokens": budget - spent - final_cost()}
        if mode != "text":
            content["entities"] = facts.entities()
            content["address_catalog"] = [list(k) for k in sorted(facts.rows)]
        else:
            content["previous_searches"] = sorted(queries)
        parsed, raw, error = backend.json_call(SEARCH, content, "search")
        entry = {"step": step, "raw": raw, "error": error}
        trace.append(entry)
        if error or not isinstance(parsed, dict):
            status = "plan_error"
            break
        action = parsed.get("action")
        if action in ("answer", "unknown"):
            status = action
            break
        new_rows, new_episodes = [], []
        if mode != "text" and action == "read":
            try:
                addresses = validate_route(parsed)
            except ValueError as exc:
                entry["error"], status = str(exc), "plan_error"
                break
            new_addresses = [k for k in addresses if k not in attempted]
            if not new_addresses:
                status = "no_progress"
                break
            for address in new_addresses:
                attempted.add(address)
                if address in facts.rows:
                    new_rows.append(facts.rows[address])
                else:
                    observations.append({"address": list(address), "status": "not_stored"})
        elif mode != "semantic" and action == "search":
            query = parsed.get("query")
            if not isinstance(query, str) or not query.strip():
                entry["error"], status = "missing query", "plan_error"
                break
            if query in queries:
                status = "no_progress"
                break
            queries.add(query)
            retrieved = episodes.search(query, top_k)
            new_episodes = [(r.id, episodes.text(r)) for r in retrieved if r.id not in selected_episodes]
            if not new_episodes:
                observations.append({"search": query, "status": "no_new_episodes"})
        else:
            entry["error"], status = "invalid action for this memory", "plan_error"
            break

        accepted = []
        deferred = []
        for row in new_rows:
            cost = backend.build(question, [row], [], 10**12)[2]["read_tokens"]
            if spent + sum(c for _, c in accepted) + cost + final_cost(
                    [r for r, _ in accepted] + [row]) <= budget:
                accepted.append((row, cost))
            else:
                deferred.append(list(row.key))
        if deferred:
            observations.append({"status": "budget_exhausted", "addresses": deferred})
            entry["deferred_addresses"] = deferred
        for start in range(0, len(accepted), batch_size):
            chunk = accepted[start:start + batch_size]
            rows = [r for r, _ in chunk]
            decoded, read, decode_raw, decode_error = backend.decode_rows(rows, sum(c for _, c in chunk))
            spent += read["read_tokens"]
            consumed = {tuple(k) for k in read["keys"]}
            selected.update((r.key, r) for r in rows if r.key in consumed)
            source_ids.update(read["sources"])
            read_keys.update(consumed)
            entry.setdefault("decodes", []).append({"raw": decode_raw, "error": decode_error,
                                                       "read_tokens": read["read_tokens"]})
            if decode_error:
                observations.extend({"address": list(k), "status": "unreadable"} for k in consumed)
            else:
                observations.extend(decoded)
        for episode_id, text in new_episodes:
            cost = backend.build(question, [], [(episode_id, text)], 10**12)[2]["read_tokens"]
            if spent + cost + final_cost(extra_episodes=[(episode_id, text)]) > budget:
                entry.setdefault("deferred_episodes", []).append(episode_id)
                continue
            spent += cost
            selected_episodes[episode_id] = text
            source_ids.add(episode_id)
            observations.append({"episode_id": episode_id, "text": text})
        if spent + final_cost() > budget:
            raise AssertionError("search consumed the reserved answer budget")

    truncated = any(t.get("deferred_addresses") or t.get("deferred_episodes") for t in trace)
    return {"facts": list(selected.values()), "episodes": list(selected_episodes.items()),
            "attempted_addresses": sorted(attempted), "read_keys": sorted(read_keys),
            "sources": sorted(source_ids), "spent_tokens": spent, "remaining_tokens": budget - spent,
            "status": status, "truncated": truncated, "trace": trace}
