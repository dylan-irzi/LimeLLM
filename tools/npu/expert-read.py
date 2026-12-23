"""Lectura aleatoria de bloques del tamaño de una matriz de experto de Gemma 4 26B-A4B
(2816 x 704 en Q4_0 = 1,115 MB) sin pasar por la caché: python3 expert-read.py ARCHIVO [segundos]
Solo lee. Un token necesita 720 bloques (30 capas x 8 expertos x 3 matrices) si no hay aciertos."""
import mmap, os, random, sys, threading, time

size = 2816 * 704 * 18 // 32
block = (size + 4095) // 4096 * 4096
seconds = float(sys.argv[2]) if len(sys.argv) > 2 else 8
fd = os.open(sys.argv[1], os.O_RDONLY | os.O_DIRECT)
last = os.fstat(fd).st_size // 4096 - block // 4096
for threads in (1, 4, 8):
    total, stop, lock = 0, time.time() + seconds, threading.Lock()
    def work(seed):
        global total
        rng, buf = random.Random(seed), mmap.mmap(-1, block)
        while time.time() < stop:
            n = os.preadv(fd, [buf], rng.randrange(last) * 4096)
            with lock:
                total += n
    t = time.time()
    pool = [threading.Thread(target=work, args=(i,)) for i in range(threads)]
    [x.start() for x in pool]; [x.join() for x in pool]
    mb = total / 1e6 / (time.time() - t)
    print('{"test":"expert_read","threads":%d,"mb_s":%.1f,"s_per_token_no_cache":%.2f}' % (threads, mb, size * 720 / 1e6 / mb))
