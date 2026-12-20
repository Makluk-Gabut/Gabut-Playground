import random
import string

TARGET = "The Makluk Gabut"
POP_PER_POSISI = 30
MUTATION_RATE = 0.05
FITNESS_BENER = 3
FITNESS_SALAH = 1

CHARSET = string.ascii_letters + string.digits + " .,"
print(f"Charset: {CHARSET!r} ({len(CHARSET)} karakter)")

populasi = [
    [random.choice(CHARSET) for _ in range(POP_PER_POSISI)]
    for _ in range(len(TARGET))
]

pernah_ada = [False] * len(TARGET)
kalimat = ""

for generasi in range(201):  # gen 0 sampe 200
    kalimat = ""
    jumlah_bener = []

    for posisi in range(len(TARGET)):
        paling_umum = max(set(populasi[posisi]), key=populasi[posisi].count)
        kalimat += paling_umum
        jumlah_bener.append(populasi[posisi].count(TARGET[posisi]))

    print(f"Gen {generasi:3d} | {kalimat!r} | bener: {jumlah_bener}")

    for posisi in range(len(TARGET)):
        if jumlah_bener[posisi] > 0:
            pernah_ada[posisi] = True
        elif pernah_ada[posisi]:
            print(f"          ^ posisi {posisi} {TARGET[posisi]!r} PUNAH")
            pernah_ada[posisi] = False

    if generasi == 200:
        break

    populasi_baru = []
    for posisi in range(len(TARGET)):
        huruf_huruf = populasi[posisi]
        weights = [
            FITNESS_BENER if h == TARGET[posisi] else FITNESS_SALAH
            for h in huruf_huruf
        ]

        generasi_baru = []
        for _ in range(POP_PER_POSISI):
            parent = random.choices(huruf_huruf, weights=weights, k=1)[0]

            if random.random() < MUTATION_RATE:
                anak = random.choice(CHARSET)
            else:
                anak = parent

            generasi_baru.append(anak)

        populasi_baru.append(generasi_baru)

    populasi = populasi_baru

print("\nBerhenti di gen 200")
print(f"Hasil akhir: {kalimat!r}")
print(f"Target     : {TARGET!r}")
