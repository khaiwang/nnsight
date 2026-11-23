"""Round-trip cost of one greenlet park/resume, and of one thread handoff over a lock pair."""
import threading
import time

from greenlet import getcurrent, greenlet

N = 200_000


def worker():
    parent = getcurrent().parent
    while True:
        parent.switch()


g = greenlet(worker)
g.switch()
start = time.perf_counter()
for _ in range(N):
    g.switch()
print(f"greenlet round trip: {1e6 * (time.perf_counter() - start) / N:.3f} us")

go, done = threading.Lock(), threading.Lock()
go.acquire(); done.acquire()
stop = False


def thread_worker():
    while True:
        go.acquire()
        if stop:
            return
        done.release()


t = threading.Thread(target=thread_worker, daemon=True)
t.start()
M = 20_000
start = time.perf_counter()
for _ in range(M):
    go.release()
    done.acquire()
print(f"thread handoff round trip (two locks): {1e6 * (time.perf_counter() - start) / M:.3f} us")
stop = True
go.release()
