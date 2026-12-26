from concurrent.futures import Future
from time import perf_counter

from run_aewo import aewo

ROLES = "ACBDACADBDCA"
ROUNDS = 20


def execute(engine, regions, roles_order=ROLES):
    agents = [engine.session() for _ in roles_order]
    responses = [[] for _ in agents]
    for r in range(ROUNDS):
        ids = dict(A=0, B=1, C=2 + r % 8, D=2 + (r + 4) % 8)
        waiting = dict(zip(agents, range(len(agents))))
        now = perf_counter()
        for s, role in zip(agents, roles_order):
            s.source_region = regions[ids[role]].signature
            s.delivered = now
        while waiting:
            group = engine.generation_order(list(waiting), 4, now)
            assert group
            if engine.use_frontier and roles_order == ROLES:
                roles = "".join(roles_order[waiting[s]] for s in group)
                assert roles == {12: "AAAA", 8: "CCCB", 4: "DDDB"}[len(waiting)]
            issued = []
            for session in group:
                j = waiting.pop(session)
                region = regions[ids[roles_order[j]]]
                q = aewo.Request(region.signature, ("redshift", "g"))
                f = Future()
                engine.pending.append((session, q, region, perf_counter(), f))
                engine.stats["requests"] += 1
                issued.append((j, f))
            with engine.cv:
                while engine.pending:
                    batch, delay = engine.frontier(perf_counter())
                    assert delay == 0
                    for row in batch:
                        engine.pending.remove(row)
                    engine._execute_batch(batch)
            for j, f in issued:
                responses[j].append(f.result())
    return responses
