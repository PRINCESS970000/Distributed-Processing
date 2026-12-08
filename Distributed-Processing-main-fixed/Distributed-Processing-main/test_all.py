import numpy as np, itertools
from data_manager import generate_synthetic_data, initialize_centers, split_into_chunks
from sequential_kmeans import run_sequential_kmeans
from multicore_kmeans import run_multicore_kmeans
from scheduler import lpt_assignment, contiguous_assignment, round_robin_assignment, compute_load_metrics

def test_assign():
    for n,w in [(10,3),(7,7),(3,5),(100,4)]:
        for f in (contiguous_assignment, round_robin_assignment):
            a=f(n,w); flat=sorted(x for l in a for x in l)
            assert flat==list(range(n)), (f.__name__,n,w)
    c=[9,1,1,1,1,1,1,1,1,1]; a=lpt_assignment(c,2)
    assert sorted(x for l in a for x in l)==list(range(10))
    loads=[sum(c[i] for i in l) for l in a]; assert max(loads)==9, loads
    print("assignment OK")

def test_correct():
    X=generate_synthetic_data(30_000,3,5); C0=initialize_centers(X,5)
    seq=run_sequential_kmeans(X,C0,max_iter=100)
    for sch in ("static","static_round_robin","dynamic","balanced"):
        for cs in (100,1000,10000,50000):
            r=run_multicore_kmeans(X,C0,n_workers=3,chunk_size=cs,max_iter=100,scheduler=sch)
            assert r["iterations"]==seq["iterations"],(sch,cs,r["iterations"],seq["iterations"])
            assert np.allclose(r["centers"],seq["centers"],atol=1e-8),(sch,cs)
            assert abs(r["inertia"]-seq["inertia"])/seq["inertia"]<1e-9
            assert r["completed_tasks"]==r["iterations"]*r["n_chunks"]
            # every chunk executed once per iteration
            ids={t["task_id"] for t in r["task_logs"]}
            assert len(ids)==len(r["task_logs"])==r["iterations"]*r["n_chunks"]
        print("correct OK",sch)
    # determinism across runs & schedulers (same chunk order => identical bits)
    a=run_multicore_kmeans(X,C0,n_workers=3,chunk_size=1000,scheduler="dynamic")
    b=run_multicore_kmeans(X,C0,n_workers=2,chunk_size=1000,scheduler="static")
    assert np.array_equal(a["centers"],b["centers"]); print("bitwise identical across schedulers OK")

def test_edge():
    X=generate_synthetic_data(250,2,3); C0=initialize_centers(X,3)
    r=run_multicore_kmeans(X,C0,n_workers=8,chunk_size=100,scheduler="balanced")  # more workers than chunks
    assert r["n_workers"]==3
    import threading; ev=threading.Event(); ev.set()
    r=run_multicore_kmeans(X,C0,n_workers=2,chunk_size=100,stop_event=ev); assert r["stopped"] and r["iterations"]==0
    try: run_multicore_kmeans(X,C0,cost_multipliers=[1,2]); assert 0
    except ValueError: pass
    print("edge OK")

if __name__ == "__main__":
    test_assign()
    test_correct()
    test_edge()
