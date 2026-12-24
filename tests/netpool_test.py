"""CPU only, no Docker: the subnet allocator of benchmarks/harness/housho_netpool.py.
    python3 tests/netpool_test.py
Unique subnets under concurrency (8 processes x 40 leases on one state directory, each process holding its leases
while the others allocate), no overlap with ranges in use, leases of dead processes expire, release, exhaustion."""
import ipaddress
import multiprocessing as mp
import subprocess
import sys
import tempfile
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "benchmarks/harness"))
from housho_netpool import SubnetPool  # noqa: E402

USED = [ipaddress.ip_network("10.213.0.0/24"), ipaddress.ip_network("10.213.1.64/26")]


def worker(state, n, q, hold):
    pool = SubnetPool("10.213.0.0/16", 27, state, used=lambda: USED)
    got = [pool.acquire(f"w{i}") for i in range(n)]
    q.put(got)
    hold.wait(60)                     # stay alive: the leases of a dead process are free again


def main():
    with tempfile.TemporaryDirectory() as state:
        hold = mp.Event(); q = mp.Queue()
        ps = [mp.Process(target=worker, args=(state, 40, q, hold)) for _ in range(8)]
        t0 = time.time()
        for p in ps: p.start()
        got = [s for _ in ps for s in q.get(timeout=120)]
        nets = [ipaddress.ip_network(s) for s in got]
        assert len(set(got)) == 320, "a subnet was handed out twice"
        assert all(n.prefixlen == 27 and n.subnet_of(ipaddress.ip_network("10.213.0.0/16")) for n in nets)
        assert not any(n.overlaps(u) for n in nets for u in USED), "a range in use was handed out"
        print(f"320 leases from 8 concurrent processes in {time.time() - t0:.2f} s: unique, none overlaps a range in use")
        pool = SubnetPool("10.213.0.0/16", 27, state, used=lambda: USED)
        assert len(pool.leases()) == 320
        mine = pool.acquire("me"); assert mine not in got
        pool.release(mine); assert mine not in pool.leases()
        hold.set()
        for p in ps: p.join()
        again = pool.acquire("after")              # the 320 leases belonged to processes that are gone
        assert len(pool.leases()) == 1 and again == "10.213.1.0/27", again
        pool.release(again)
        print("leases of ended processes expired; first free subnet is handed out again")
    with tempfile.TemporaryDirectory() as state:
        small = SubnetPool("10.213.0.0/28", 29, state, used=lambda: [])
        assert [small.acquire(), small.acquire()] == ["10.213.0.0/29", "10.213.0.8/29"]
        try:
            small.acquire(); raise AssertionError("exhausted pool did not raise")
        except RuntimeError as e:
            print("exhaustion reported:", e)
        # a lease held by a pid that is not running
        dead = subprocess.Popen(["true"]); dead.wait()
        p = Path(state) / "leases.json"
        p.write_text('{"10.213.0.0/29": {"pid": %d, "start": 1}}' % dead.pid)
        assert small.acquire() == "10.213.0.0/29"
    for bad in (dict(pool="8.8.0.0/16"), dict(pool="10.213.0.0/16", prefix=30), dict(pool="10.213.0.0/24", prefix=20)):
        try:
            SubnetPool(state_dir=tempfile.mkdtemp(), **bad); raise AssertionError(f"accepted {bad}")
        except ValueError:
            pass
    print("OK")


if __name__ == "__main__":
    main()
