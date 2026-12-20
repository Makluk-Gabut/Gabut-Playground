# Evolusi Huruf: "The Makluk Gabut"

## Nama File

```
evolusi_huruf.py
```

## Cara Menjalankan

Tidak butuh install apa-apa. Hanya pakai `random` dan `string`
dari standard library Python 3.

```bash
python evolusi_huruf.py
```

Di Linux / macOS yang `python`-nya masih Python 2:

```bash
python3 evolusi_huruf.py
```

Outputnya langsung jalan 201 generasi (gen 0 sampai 200) di terminal:

```
Charset: 'abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789 .,' (65 karakter)
Gen   0 | '6Di8FXjj3tVj4rcj' | bener: [1, 2, 0, 0, 0, 0, 1, 0, 0, 0, 1, 1, 0, 0, 0, 1]
Gen   1 | 'ihiuFLkCSN Gvrct' | bener: [3, 5, 0, 0, 0, 0, 3, 0, 0, 0, 4, 5, 0, 0, 0, 6]
...
Gen 200 | 'The Makluk Gabut' | bener: [29, 29, 24, 27, 24, 27, 30, 28, 30, 27, 28, 22, 28, 28, 24, 27]

Berhenti di gen 200
Hasil akhir: 'The Makluk Gabut'
Target     : 'The Makluk Gabut'
```

`bener` adalah jumlah karakter benar dari 30 individu di tiap posisi.
Kalimat yang ditampilkan adalah karakter paling umum di tiap posisi,
bukan satu individu.

### Mengubah Parameter

Semua parameter ada di atas file, tinggal edit:

```python
TARGET = "The Makluk Gabut"   # ganti kalimat targetnya
POP_PER_POSISI = 30           # individu per posisi
MUTATION_RATE = 0.05          # peluang mutasi per anak
FITNESS_BENER = 3             # weight karakter benar
FITNESS_SALAH = 1             # weight karakter salah
```

Catatan: kalau target diganti pakai karakter di luar charset
(`a-z A-Z 0-9 spasi . ,`), karakter itu tidak akan pernah muncul
dan posisinya akan 0 selamanya. Tambahkan dulu karakternya ke `CHARSET`.

Hasil tiap run berbeda karena tidak pakai seed. Untuk hasil yang
bisa diulang persis, tambahkan `random.seed(42)` di awal file.

## Kekurangan

**1. Tiap posisi independen, tidak ada struktur kalimat**
Posisi 0 tidak tahu apa-apa soal posisi 1. Kode ini tidak belajar
bahasa, tidak belajar urutan, tidak belajar kata. Dia cuma 16 masalah
terpisah yang masing-masing mengejar 1 karakter. Target yang lebih
panjang tidak jadi lebih sulit secara struktur, cuma lebih banyak
posisi yang harus ditunggu mutasinya.

**2. Fitness butuh target yang sudah diketahui**
Weight 3 vs 1 dihitung dengan membandingkan ke `TARGET` secara langsung.
Di evolusi sebenarnya tidak ada yang tahu jawaban benarnya, yang ada
cuma lingkungan yang bikin individu tertentu lebih sering beranak.
Di sini "lingkungan"-nya adalah oracle yang tahu target persis.

**3. Fitness-nya biner**
Karakter cuma dinilai benar (3) atau salah (1). `T` dan `t` di posisi 0
dinilai sama salahnya dengan `9` atau `,`, padahal secara bentuk lebih
dekat. Tidak ada gradasi, jadi tidak ada sinyal untuk mendekat pelan-pelan.
Satu-satunya jalan menuju karakter benar adalah mutasi acak yang
langsung kena persis, peluangnya `1/65` per mutasi.

**4. Bottleneck-nya di kemunculan pertama, bukan di seleksi**
Kalau karakter benar belum ada di populasi, seleksi tidak bisa
memperbanyaknya. Di run contoh, spasi di posisi 3 baru muncul di
generasi 109 dari 200. Separuh waktu habis untuk menunggu, bukan
untuk menyebar. Begitu muncul, penyebarannya cuma butuh sekitar
3 generasi untuk jadi konsensus.

**5. Tidak pernah konvergen total**
Mutation rate tetap 5% berarti tiap generasi selalu ada karakter
salah baru yang lahir dari parent benar. Populasi stabil di sekitar
22-30 dari 30 per posisi dan berosilasi di situ selamanya
(mutation-selection balance). Program berhenti karena generasi
habis di 200, bukan karena selesai.

**6. Karakter benar bisa punah karena sial**
Populasi kecil (30) dan weight cuma 3 vs 1, jadi karakter benar yang
jumlahnya masih 1-2 bisa tidak terpilih sama sekali dalam satu
generasi (genetic drift) atau anaknya bermutasi. Kalau punah, harus
menunggu mutasi menemukannya lagi dari nol.

**7. Mutasi uniform, tidak realistis**
Mutasi memilih karakter baru secara merata dari 65 karakter.
Di biologi, mutasi biasanya perubahan kecil dari karakter aslinya,
bukan lompat ke karakter manapun dengan peluang sama. Di sini `a`
bermutasi jadi `Z`, `7`, dan `b` dengan peluang yang persis sama.

**8. Tidak ada crossover**
Anak hanya punya satu parent. Penemuan bagus di posisi berbeda
tidak pernah digabung lewat perkawinan, karena memang tiap posisi
punya populasi sendiri. Ini lebih mirip seleksi gen per lokus
daripada genetic algorithm pada umumnya.

**9. Sensitif ke parameter, tanpa jaminan**
Mutation rate terlalu tinggi dan seleksi kalah, populasi tidak pernah
menyimpan informasi (error catastrophe). Terlalu rendah dan karakter
yang belum muncul tidak akan pernah muncul. Fitness benar terlalu
kecil dan drift mengalahkan seleksi. Tidak ada mekanisme adaptif
yang menyesuaikan parameter ini sendiri selama jalan.
