# -*- coding: utf-8 -*-
# Lab 2: Benchmark RSA, AES-GCM, 3DES-CBC
# Eksport: CSV/TXT/PNG (backend Agg bez GUI)

import os
import time
import csv
import platform
from dataclasses import dataclass
from typing import List, Tuple
from datetime import datetime

# Backend bez GUI dla wykresów
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

# Kryptografia
from cryptography.hazmat.primitives.asymmetric import rsa, padding
from cryptography.hazmat.primitives import hashes
from cryptography.hazmat.backends import default_backend

try:
    from Cryptodome.Cipher import AES as AES_C, DES3
    from Cryptodome.Random import get_random_bytes
    from Cryptodome.Util.Padding import pad, unpad
except ImportError:
    from Crypto.Cipher import AES as AES_C, DES3
    from Crypto.Random import get_random_bytes
    from Crypto.Util.Padding import pad, unpad

# ===================== Konfiguracja =====================

TAG = datetime.now().strftime("%Y%m%d-%H%M%S")
OUT_DIR = f"lab2_results_{TAG}"
os.makedirs(OUT_DIR, exist_ok=True)

# Keygen: liczba generowanych kluczy
KEY_COUNTS = [1, 10, 100, 1000]  # możesz skrócić podczas prób

# Algorytmy i długości kluczy
RSA_SIZES = [2048, 3072]  # opcjonalnie dodaj 4096
RSA_SIZES_OPT = [4096]
AES_SIZES = [128, 256]
TDES_SIZE_BITS = 168  # keying option 1 (24B z parzystością → efektywnie 168b)

# Dane: rozmiary dla AES/3DES
DATA_SIZES = [
    128,
    512,
    2048,
    8192,
    32768,
    1048576,
    4194304,
    16777216,
]  # B
REPEATS = 30
WARMUP_DROP = 2  # odrzucamy pierwsze 1-2 pomiary

# RSA: małe wiadomości (OAEP)
RSA_MSG_SIZES = [16, 64, 128, 190, 256, 300]  # odsiane wg limitu OAEP
RSA_REPEATS = 30
RSA_WARMUP_DROP = 2

# ===================== Narzędzia pomocnicze =====================

@dataclass
class Stats:
    avg: float
    med: float
    p95: float

def compute_stats(samples: List[float]) -> Stats:
    arr = np.array(samples, dtype=float)
    if arr.size == 0:
        return Stats(0.0, 0.0, 0.0)
    return Stats(
        avg=float(arr.mean()),
        med=float(np.median(arr)),
        p95=float(np.percentile(arr, 95)),
    )

def save_csv(path: str, header: List[str], rows: List[List]):
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)

def save_txt(path: str, text: str):
    with open(path, "w", encoding="utf-8") as f:
        f.write(text)

def human_mb_per_s(bytes_count: int, seconds: float) -> float:
    if seconds <= 0:
        return 0.0
    return (bytes_count / (1024 * 1024)) / seconds

def system_info() -> str:
    return (
        f"Python: {platform.python_version()}\n"
        f"Platform: {platform.platform()}\n"
        f"Processor: {platform.processor()}\n"
        f"Machine: {platform.machine()}\n"
    )

# ===================== Generowanie kluczy =====================

def bench_keygen_rsa(bits: int, count: int) -> Tuple[List[float], float]:
    times = []
    t0 = time.perf_counter()
    for _ in range(count):
        s = time.perf_counter()
        _ = rsa.generate_private_key(
            public_exponent=65537, key_size=bits, backend=default_backend()
        )
        times.append(time.perf_counter() - s)
    total = time.perf_counter() - t0
    return times, total

def bench_keygen_aes(bits: int, count: int) -> Tuple[List[float], float]:
    key_len = bits // 8
    times = []
    t0 = time.perf_counter()
    for _ in range(count):
        s = time.perf_counter()
        _ = get_random_bytes(key_len)
        times.append(time.perf_counter() - s)
    total = time.perf_counter() - t0
    return times, total

def bench_keygen_3des(count: int) -> Tuple[List[float], float]:
    times = []
    t0 = time.perf_counter()
    for _ in range(count):
        s = time.perf_counter()
        k = DES3.adjust_key_parity(get_random_bytes(24))
        # wymuś walidację klucza
        _ = DES3.new(k, DES3.MODE_CBC, iv=b"\x00" * 8)
        times.append(time.perf_counter() - s)
    total = time.perf_counter() - t0
    return times, total

# ===================== Szyfrowanie/Deszyfrowanie =====================

def rsa_oaep_encrypt_decrypt_time(key_bits: int, msg: bytes) -> Tuple[float, float]:
    private_key = rsa.generate_private_key(
        public_exponent=65537, key_size=key_bits, backend=default_backend()
    )
    public_key = private_key.public_key()
    pad = padding.OAEP(
        mgf=padding.MGF1(algorithm=hashes.SHA256()),
        algorithm=hashes.SHA256(),
        label=None,
    )
    # encrypt
    s = time.perf_counter()
    ct = public_key.encrypt(msg, pad)
    enc_t = time.perf_counter() - s
    # decrypt
    s = time.perf_counter()
    pt = private_key.decrypt(ct, pad)
    dec_t = time.perf_counter() - s
    assert pt == msg
    return enc_t, dec_t

def aes_gcm_encrypt_decrypt_time(key_bits: int, data: bytes) -> Tuple[float, float]:
    key = get_random_bytes(key_bits // 8)
    nonce = get_random_bytes(12)
    # encrypt
    s = time.perf_counter()
    cipher = AES_C.new(key, AES_C.MODE_GCM, nonce=nonce)
    ct, tag = cipher.encrypt_and_digest(data)
    enc_t = time.perf_counter() - s
    # decrypt
    s = time.perf_counter()
    cipher2 = AES_C.new(key, AES_C.MODE_GCM, nonce=nonce)
    pt = cipher2.decrypt_and_verify(ct, tag)
    dec_t = time.perf_counter() - s
    assert pt == data
    return enc_t, dec_t

def tdes_cbc_encrypt_decrypt_time(data: bytes) -> Tuple[float, float]:
    key = DES3.adjust_key_parity(get_random_bytes(24))
    iv = get_random_bytes(8)
    # encrypt (PKCS#7 padding)
    s = time.perf_counter()
    cipher = DES3.new(key, DES3.MODE_CBC, iv=iv)
    ct = cipher.encrypt(pad(data, 8))
    enc_t = time.perf_counter() - s
    # decrypt
    s = time.perf_counter()
    cipher2 = DES3.new(key, DES3.MODE_CBC, iv=iv)
    pt = unpad(cipher2.decrypt(ct), 8)
    dec_t = time.perf_counter() - s
    assert pt == data
    return enc_t, dec_t

# ===================== Pomiary i wykresy =====================

def measure_keygen():
    rows = []
    # RSA
    for bits in RSA_SIZES + []:  # dodaj RSA_SIZES_OPT by uruchomić 4096
        for count in KEY_COUNTS:
            times, total = bench_keygen_rsa(bits, count)
            kept = times[WARMUP_DROP:] if len(times) > WARMUP_DROP else times
            st = compute_stats(kept)
            rows.append(["RSA", bits, count, st.avg, st.med, st.p95, total])
    # AES
    for bits in AES_SIZES:
        for count in KEY_COUNTS:
            times, total = bench_keygen_aes(bits, count)
            kept = times[WARMUP_DROP:] if len(times) > WARMUP_DROP else times
            st = compute_stats(kept)
            rows.append(["AES", bits, count, st.avg, st.med, st.p95, total])
    # 3DES
    for count in KEY_COUNTS:
        times, total = bench_keygen_3des(count)
        kept = times[WARMUP_DROP:] if len(times) > WARMUP_DROP else times
        st = compute_stats(kept)
        rows.append(["3DES", 168, count, st.avg, st.med, st.p95, total])

    path = os.path.join(OUT_DIR, "keygen_stats.csv")
    save_csv(
        path,
        ["algo", "key_bits", "count", "avg_s", "median_s", "p95_s", "total_s"],
        rows,
    )
    save_txt(os.path.join(OUT_DIR, "keygen_stats.txt"), "\n".join(str(r) for r in rows))
    return rows

def measure_encdec_stream():
    # AES-GCM i 3DES-CBC dla danych od 128 B do 16 MB
    rows = []
    thr_rows = []
    for size in DATA_SIZES:
        data = os.urandom(size)
        # AES 128 / 256
        for bits in AES_SIZES:
            enc_times, dec_times = [], []
            for _ in range(REPEATS):
                et, dt = aes_gcm_encrypt_decrypt_time(bits, data)
                enc_times.append(et)
                dec_times.append(dt)
            kept_e = enc_times[WARMUP_DROP:]
            kept_d = dec_times[WARMUP_DROP:]
            st_e = compute_stats(kept_e)
            st_d = compute_stats(kept_d)
            rows.append(
                [
                    "AES-GCM",
                    bits,
                    size,
                    st_e.avg,
                    st_e.med,
                    st_e.p95,
                    st_d.avg,
                    st_d.med,
                    st_d.p95,
                ]
            )
            thr_rows.append(
                [
                    "AES-GCM",
                    bits,
                    size,
                    human_mb_per_s(size, st_e.avg),
                    human_mb_per_s(size, st_d.avg),
                ]
            )
        # 3DES
        enc_times, dec_times = [], []
        for _ in range(REPEATS):
            et, dt = tdes_cbc_encrypt_decrypt_time(data)
            enc_times.append(et)
            dec_times.append(dt)
        kept_e = enc_times[WARMUP_DROP:]
        kept_d = dec_times[WARMUP_DROP:]
        st_e = compute_stats(kept_e)
        st_d = compute_stats(kept_d)
        rows.append(
            [
                "3DES-CBC",
                168,
                size,
                st_e.avg,
                st_e.med,
                st_e.p95,
                st_d.avg,
                st_d.med,
                st_d.p95,
            ]
        )
        thr_rows.append(
            [
                "3DES-CBC",
                168,
                size,
                human_mb_per_s(size, st_e.avg),
                human_mb_per_s(size, st_d.avg),
            ]
        )

    encdec_path = os.path.join(OUT_DIR, "encdec_stats.csv")
    save_csv(
        encdec_path,
        [
            "algo",
            "key_bits",
            "data_bytes",
            "enc_avg_s",
            "enc_median_s",
            "enc_p95_s",
            "dec_avg_s",
            "dec_median_s",
            "dec_p95_s",
        ],
        rows,
    )
    save_txt(os.path.join(OUT_DIR, "encdec_stats.txt"), "\n".join(str(r) for r in rows))

    thr_path = os.path.join(OUT_DIR, "throughput.csv")
    save_csv(thr_path, ["algo", "key_bits", "data_bytes", "enc_MBps", "dec_MBps"], thr_rows)
    return rows, thr_rows

def measure_rsa_small_msgs():
    rows = []
    for bits in RSA_SIZES:
        key_bytes = bits // 8
        # limit OAEP(SHA-256): mLen <= k - 2*hLen - 2
        max_len = max(0, key_bytes - 2 * 32 - 2)
        for size in RSA_MSG_SIZES:
            if size > max_len or size <= 0:
                continue
            msg = os.urandom(size)
            enc_times, dec_times = [], []
            for _ in range(RSA_REPEATS):
                et, dt = rsa_oaep_encrypt_decrypt_time(bits, msg)
                enc_times.append(et)
                dec_times.append(dt)
            kept_e = enc_times[RSA_WARMUP_DROP:]
            kept_d = dec_times[RSA_WARMUP_DROP:]
            st_e = compute_stats(kept_e)
            st_d = compute_stats(kept_d)
            rows.append(
                [
                    "RSA-OAEP",
                    bits,
                    size,
                    st_e.avg,
                    st_e.med,
                    st_e.p95,
                    st_d.avg,
                    st_d.med,
                    st_d.p95,
                ]
            )
    path = os.path.join(OUT_DIR, "rsa_small_msgs.csv")
    save_csv(
        path,
        [
            "algo",
            "key_bits",
            "msg_bytes",
            "enc_avg_s",
            "enc_median_s",
            "enc_p95_s",
            "dec_avg_s",
            "dec_median_s",
            "dec_p95_s",
        ],
        rows,
    )
    save_txt(os.path.join(OUT_DIR, "rsa_small_msgs.txt"), "\n".join(str(r) for r in rows))
    return rows

# ===================== Wykresy =====================

def plot_keygen(rows):
    # rows: ["algo","key_bits","count","avg_s","median_s","p95_s","total_s"]
    algos = {}
    for algo, bits, count, avg, med, p95, total in rows:
        key = f"{algo}-{bits}"
        algos.setdefault(key, []).append((int(count), float(total)))
    plt.figure(figsize=(8, 5))
    for label, series in algos.items():
        series = sorted(series, key=lambda x: x[0])
        xs = [c for c, _ in series]
        ys = [t for _, t in series]
        plt.plot(xs, ys, marker="o", label=label)
    plt.xscale("log", base=10)
    plt.yscale("log", base=10)
    plt.xlabel("Liczba kluczy (log10)")
    plt.ylabel("Łączny czas [s] (log10)")
    plt.title("Keygen: łączny czas vs liczba kluczy")
    plt.grid(True, which="both", ls="--", alpha=0.4)
    plt.legend()
    fname = os.path.join(OUT_DIR, "keygen_total_time.png")
    plt.tight_layout()
    plt.savefig(fname, dpi=150)
    plt.close()

def plot_encdec(rows):
    # rows enc/dec: ["algo","key_bits","data_bytes", enc_avg, enc_med, enc_p95, dec_avg, dec_med, dec_p95]
    grouped = {}
    for algo, bits, size, ea, em, ep, da, dm, dp in rows:
        key = f"{algo}-{bits}"
        grouped.setdefault(key, []).append((int(size), float(ea), float(da)))
    plt.figure(figsize=(9, 5))
    for label, series in grouped.items():
        series = sorted(series, key=lambda x: x[0])
        xs = [s for s, _, _ in series]
        enc = [ea for _, ea, _ in series]
        dec = [da for _, _, da in series]
        plt.plot(xs, enc, marker="o", label=f"{label} enc")
        plt.plot(xs, dec, marker="s", label=f"{label} dec")
    plt.xscale("log", base=2)
    plt.yscale("log", base=10)
    plt.xlabel("Rozmiar danych [B] (log2)")
    plt.ylabel("Czas [s] (log10)")
    plt.title("Czas szyfrowania i deszyfracji vs rozmiar danych")
    plt.grid(True, which="both", ls="--", alpha=0.4)
    plt.legend()
    fname = os.path.join(OUT_DIR, "encdec_time.png")
    plt.tight_layout()
    plt.savefig(fname, dpi=150)
    plt.close()

def plot_throughput(rows):
    # rows thr: ["algo","key_bits","data_bytes","enc_MBps","dec_MBps"]
    grouped = {}
    for algo, bits, size, encMB, decMB in rows:
        key = f"{algo}-{bits}"
        grouped.setdefault(key, []).append((int(size), float(encMB), float(decMB)))
    plt.figure(figsize=(9, 5))
    for label, series in grouped.items():
        series = sorted(series, key=lambda x: x[0])
        xs = [s for s, _, _ in series]
        enc = [e for _, e, _ in series]
        dec = [d for _, _, d in series]
        plt.plot(xs, enc, marker="o", label=f"{label} enc")
        plt.plot(xs, dec, marker="s", label=f"{label} dec")
    plt.xscale("log", base=2)
    plt.xlabel("Rozmiar danych [B] (log2)")
    plt.ylabel("Przepustowość [MB/s]")
    plt.title("Przepustowość vs rozmiar danych")
    plt.grid(True, which="both", ls="--", alpha=0.4)
    plt.legend()
    fname = os.path.join(OUT_DIR, "throughput.png")
    plt.tight_layout()
    plt.savefig(fname, dpi=150)
    plt.close()

# ===================== Main =====================

if __name__ == "__main__":
    # Zapis informacji o systemie
    save_txt(os.path.join(OUT_DIR, "system_info.txt"), system_info())

    # 1) Keygen
    krows = measure_keygen()
    plot_keygen(krows)

    # 2) Szyfrowanie/deszyfracja: AES/3DES streaming
    erows, thr = measure_encdec_stream()
    plot_encdec(erows)
    plot_throughput(thr)

    # 3) RSA małe wiadomości
    rrows = measure_rsa_small_msgs()

    print(f"Wyniki zapisano w katalogu: {OUT_DIR}")