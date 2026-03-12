import hashlib
import secrets
from typing import Dict, List, Optional

import numpy as np
from scipy import stats
import ascon

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


class HashAnalyzer:
    """
    Analizator funkcji skrótu:
    - Test odległości Hamminga (efekt lawinowy)
    - Test predykcji bitów (P(bit=1) ~ 50%)
    - Test serii (Wald-Wolfowitz, losowość sekwencji bitów)
    """

    def __init__(self, num_samples: int = 10_000, msg_len_bytes: int = 64):
        self.num_samples = num_samples
        self.msg_len_bytes = msg_len_bytes

        # Funkcje zgodne ze sprawozdaniem: SHA-256, SHA-512, SHA3-512, ASCON-Hash
        self.hash_functions: Dict[str, callable] = {
            "SHA-256": self._sha256,
            "SHA-512": self._sha512,
            "SHA3-512": self._sha3_512,
            "ASCON-Hash": self._ascon_hash,
        }

    # ------------------------ Funkcje skrótu ------------------------ #

    def _sha256(self, data: bytes) -> bytes:
        return hashlib.sha256(data).digest()

    def _sha512(self, data: bytes) -> bytes:
        return hashlib.sha512(data).digest()

    def _sha3_256(self, data: bytes) -> bytes:
        """Dodatkowo, jeśli kiedyś chcesz testować SHA3-256."""
        return hashlib.sha3_256(data).digest()

    def _sha3_512(self, data: bytes) -> bytes:
        return hashlib.sha3_512(data).digest()

    def _ascon_hash(self, data: bytes) -> bytes:
        # Ascon-Hash, 256 bitów (32 bajty)
        return ascon.hash(data, variant="Ascon-Hash", hashlength=32)

    # -------------------- Generowanie danych ------------------------ #

    def generate_random_data(self, size: Optional[int] = None) -> List[bytes]:
        """Generuje num_samples losowych wiadomości o zadanej długości."""
        length = size if size is not None else self.msg_len_bytes
        return [secrets.token_bytes(length) for _ in range(self.num_samples)]

    @staticmethod
    def hamming_distance(hash1: bytes, hash2: bytes) -> int:
        """Odległość Hamminga między dwoma hashami (po bitach)."""
        return sum((b1 ^ b2).bit_count() for b1, b2 in zip(hash1, hash2))

    # ---------------- Test 1: odległość Hamminga -------------------- #

    def test_hamming_distance(self, hash_name: str) -> Dict:
        """
        Test efektu lawinowego:
        - losowa wiadomość
        - zmiana jednego losowego bitu wejścia
        - odległość Hamminga między hashami
        - test T-Studenta dla średniej odległości vs. 50% bitów
        """
        hash_func = self.hash_functions[hash_name]
        hash_size_bits = len(hash_func(b"test")) * 8
        expected_value = hash_size_bits / 2.0

        print(f"\n{'=' * 60}")
        print(f"Test odległości Hamminga dla {hash_name}")
        print(f"{'=' * 60}")

        distances: List[int] = []

        test_data = self.generate_random_data()

        for i, data in enumerate(test_data):
            if (i + 1) % 1000 == 0:
                print(
                    f"Przetworzono {i + 1}/{self.num_samples} próbek..."
                )

            hash1 = hash_func(data)

            data_array = bytearray(data)
            byte_pos = secrets.randbelow(len(data_array))
            bit_pos = secrets.randbelow(8)
            data_array[byte_pos] ^= 1 << bit_pos

            hash2 = hash_func(bytes(data_array))

            distance = self.hamming_distance(hash1, hash2)
            distances.append(distance)

        distances_array = np.asarray(distances, dtype=np.int32)
        avg_distance = float(distances_array.mean())
        std_distance = float(distances_array.std(ddof=1))
        min_distance = int(distances_array.min())
        max_distance = int(distances_array.max())

        # Test T-Studenta: H0: E[odległość] = hash_size_bits / 2
        t_stat, p_value = stats.ttest_1samp(
            distances_array, expected_value
        )
        z_approx = abs(t_stat)  # dla dużego N ~ N(0,1)
        t_crit = stats.t.ppf(1.0 - 0.025, df=self.num_samples - 1)
        passed = abs(t_stat) < t_crit

        avg_percent = avg_distance / hash_size_bits * 100.0
        min_percent = min_distance / hash_size_bits * 100.0
        max_percent = max_distance / hash_size_bits * 100.0

        print("\nWyniki:")
        print(f"  Rozmiar hasza: {hash_size_bits} bitów")
        print(f"  Wartość oczekiwana: {expected_value:.2f} bitów (50%)")
        print(
            f"  Średnia odległość: {avg_distance:.2f} bitów "
            f"({avg_percent:.2f}%)"
        )
        print(f"  Odchylenie standardowe: {std_distance:.2f}")
        print(
            f"  Min odległość: {min_distance} bitów "
            f"({min_percent:.2f}%)"
        )
        print(
            f"  Max odległość: {max_distance} bitów "
            f"({max_percent:.2f}%)"
        )
        print(
            f"  Statystyka |Z| (≈|t|): {z_approx:.2f}, "
            f"kryt. t ≈ {t_crit:.2f}, p = {p_value:.3g}"
        )
        print(
            "  Test T-Studenta (α=5%): "
            f"{'PASSED' if passed else 'FAILED'}"
        )

        return {
            "hash_name": hash_name,
            "hash_size": hash_size_bits,
            "distances": distances,
            "avg": avg_distance,
            "std": std_distance,
            "min": min_distance,
            "max": max_distance,
            "z_statistic": float(z_approx),
            "expected": expected_value,
            "avg_percent": avg_percent,
            "min_percent": min_percent,
            "max_percent": max_percent,
        }

    # -------------- Test 2: predykcja bitów ------------------------- #

    def test_bit_prediction(self, hash_name: str) -> Dict:
        """
        Test predykcji bitów:
        - dla każdej pozycji bitowej liczymy P(bit=1)
        - sprawdzamy, czy średnie P(1) ~ 50%
        - T-Student dla średniej P(1) względem 0.5
        """
        hash_func = self.hash_functions[hash_name]
        hash_size_bits = len(hash_func(b"test")) * 8

        print(f"\n{'=' * 60}")
        print(f"Test predykcji bitów dla {hash_name}")
        print(f"{'=' * 60}")

        bit_counts = np.zeros(hash_size_bits, dtype=np.int64)
        test_data = self.generate_random_data()

        for i, data in enumerate(test_data):
            if (i + 1) % 1000 == 0:
                print(
                    f"Przetworzono {i + 1}/{self.num_samples} próbek..."
                )

            digest = hash_func(data)
            # Bity w kolejności big-endian (MSB -> LSB)
            bits = np.unpackbits(
                np.frombuffer(digest, dtype=np.uint8),
                bitorder="big",
            )
            bit_counts += bits

        # P(1) dla każdej pozycji
        prob_one = bit_counts / float(self.num_samples)
        probabilities_pct = prob_one * 100.0

        avg_prob_pct = float(probabilities_pct.mean())
        std_prob_pct = float(probabilities_pct.std(ddof=1))
        min_prob_pct = float(probabilities_pct.min())
        max_prob_pct = float(probabilities_pct.max())

        # Test T-Studenta dla średniego P(1) (w skali 0..1)
        t_stat, p_value = stats.ttest_1samp(prob_one, 0.5)
        z_approx = abs(t_stat)
        t_crit = stats.t.ppf(1.0 - 0.025, df=hash_size_bits - 1)
        passed = abs(t_stat) < t_crit

        print("\nWyniki:")
        print(
            f"  Średnie prawdopodobieństwo P(1): "
            f"{avg_prob_pct:.2f}%"
        )
        print(
            f"  Odchylenie standardowe P(1) po bitach: "
            f"{std_prob_pct:.2f}%"
        )
        print(f"  Min P(1): {min_prob_pct:.2f}%")
        print(f"  Max P(1): {max_prob_pct:.2f}%")
        print(
            f"  Statystyka |Z| (≈|t|): {z_approx:.2f}, "
            f"kryt. t ≈ {t_crit:.2f}, p = {p_value:.3g}"
        )
        print(
            "  Test T-Studenta (α=5%): "
            f"{'PASSED' if passed else 'FAILED'}"
        )

        return {
            "hash_name": hash_name,
            "hash_size": hash_size_bits,
            "probabilities": probabilities_pct,
            "avg": avg_prob_pct,
            "std": std_prob_pct,
            "min": min_prob_pct,
            "max": max_prob_pct,
            "z_statistic": float(z_approx),
        }

    # -------------- Test 3: test serii (Wald-Wolfowitz) -------------- #

    def test_series(self, hash_name: str) -> Dict:
        """
        Test serii (Wald-Wolfowitz):
        - dla każdego hasha liczymy liczbę serii (zmian 0/1)
        - porównujemy z wartością oczekiwaną
        - liczymy Z dla każdej próbki
        - sprawdzamy, w ilu przypadkach |Z| > 1.96 (~5%)
        """
        hash_func = self.hash_functions[hash_name]
        hash_size_bits = len(hash_func(b"test")) * 8

        print(f"\n{'=' * 60}")
        print(f"Test serii (Wald-Wolfowitz) dla {hash_name}")
        print(f"{'=' * 60}")

        z_statistics: List[float] = []
        failed_count = 0
        z_crit = stats.norm.ppf(1.0 - 0.025)  # ~1.96

        test_data = self.generate_random_data()

        for i, data in enumerate(test_data):
            if (i + 1) % 1000 == 0:
                print(
                    f"Przetworzono {i + 1}/{self.num_samples} próbek..."
                )

            digest = hash_func(data)
            bits = np.unpackbits(
                np.frombuffer(digest, dtype=np.uint8),
                bitorder="big",
            )

            n1 = int(bits.sum())
            n0 = hash_size_bits - n1

            if n0 == 0 or n1 == 0:
                # skrajnie mało prawdopodobne dla funkcji skrótu,
                # ale wtedy test serii jest nieokreślony
                continue

            # liczba serii (zmian 0/1)
            runs = 1 + int(np.count_nonzero(bits[1:] != bits[:-1]))

            expected_runs = (2.0 * n0 * n1) / (n0 + n1) + 1.0
            numerator = (
                2.0 * n0 * n1 * (2.0 * n0 * n1 - n0 - n1)
            )
            denominator = (
                (n0 + n1) ** 2 * (n0 + n1 - 1)
            )

            if denominator <= 0 or numerator <= 0:
                continue

            variance = numerator / denominator
            sd = float(np.sqrt(variance))
            if sd <= 0:
                continue

            z = abs((runs - expected_runs) / sd)
            z_statistics.append(z)

            if z > z_crit:
                failed_count += 1

        if not z_statistics:
            raise RuntimeError("Brak danych Z w teście serii (nietypowy przypadek).")

        z_array = np.asarray(z_statistics, dtype=float)
        avg_z = float(z_array.mean())
        std_z = float(z_array.std(ddof=1))
        min_z = float(z_array.min())
        max_z = float(z_array.max())
        fail_percent = failed_count / len(z_statistics) * 100.0
        passed = fail_percent < 5.0

        print("\nWyniki:")
        print(
            f"  Liczba testowanych hashów: {len(z_statistics)} "
            f"(z {self.num_samples})"
        )
        print(f"  Średnia statystyka Z: {avg_z:.2f}")
        print(f"  Odchylenie standardowe Z: {std_z:.2f}")
        print(f"  Min Z: {min_z:.2f}")
        print(f"  Max Z: {max_z:.2f}")
        print(
            f"  Liczba nieudanych testów (|Z| > {z_crit:.2f}): "
            f"{failed_count}"
        )
        print(f"  Procent nieudanych: {fail_percent:.2f}%")
        print(
            f"  Test ogólny: {'PASSED' if passed else 'FAILED'} "
            "(oczekiwane <5% nieudanych)"
        )

        return {
            "hash_name": hash_name,
            "hash_size": hash_size_bits,
            "z_statistics": z_statistics,
            "avg": avg_z,
            "std": std_z,
            "min": min_z,
            "max": max_z,
            "failed_count": failed_count,
            "fail_percent": fail_percent,
        }

    # ------------------- Wykresy: Hamming --------------------------- #

    def plot_hamming_results(self, results: List[Dict], save_path: Optional[str] = None) -> None:
        """Histogramy odległości Hamminga."""
        fig, axes = plt.subplots(
            1, len(results), figsize=(6 * len(results), 5)
        )

        if len(results) == 1:
            axes = [axes]

        for idx, result in enumerate(results):
            ax = axes[idx]
            distances = result["distances"]
            hash_name = result["hash_name"]
            expected = result["expected"]

            ax.hist(
                distances,
                bins=50,
                alpha=0.7,
                color="steelblue",
                edgecolor="black",
            )
            ax.axvline(
                expected,
                color="red",
                linestyle="--",
                linewidth=2,
                label=f"Oczekiwana: {expected:.0f}",
            )
            ax.axvline(
                result["avg"],
                color="green",
                linestyle="-",
                linewidth=2,
                label=f"Średnia: {result['avg']:.2f}",
            )

            ax.set_xlabel("Odległość Hamminga [bity]", fontsize=12)
            ax.set_ylabel("Częstość", fontsize=12)
            ax.set_title(
                f"{hash_name}\nTest odległości Hamminga",
                fontsize=14,
                fontweight="bold",
            )
            ax.legend()
            ax.grid(True, alpha=0.3)

            stats_text = (
                f"|Z| ≈ {result['z_statistic']:.2f}\n"
                f"SD = ±{result['std']:.2f}\n"
                f"Min = {result['min']}\n"
                f"Max = {result['max']}"
            )
            ax.text(
                0.02,
                0.98,
                stats_text,
                transform=ax.transAxes,
                verticalalignment="top",
                bbox=dict(
                    boxstyle="round",
                    facecolor="wheat",
                    alpha=0.5,
                ),
                fontsize=10,
            )

        plt.tight_layout()

        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches="tight")
            print(f"\nWykres zapisany: {save_path}")

    # ----------------- Wykresy: predykcja bitów --------------------- #

    def plot_bit_prediction_results(self, results: List[Dict], save_path: Optional[str] = None) -> None:
        """Wykres P(1) dla każdego bitu."""
        fig, axes = plt.subplots(
            1, len(results), figsize=(8 * len(results), 5)
        )

        if len(results) == 1:
            axes = [axes]

        for idx, result in enumerate(results):
            ax = axes[idx]
            probabilities = result["probabilities"]
            hash_name = result["hash_name"]
            bit_positions = np.arange(len(probabilities))

            ax.plot(
                bit_positions,
                probabilities,
                "o",
                markersize=2,
                alpha=0.6,
                color="steelblue",
            )
            ax.axhline(
                50,
                color="red",
                linestyle="--",
                linewidth=2,
                label="Oczekiwane: 50%",
            )
            ax.axhline(
                result["avg"],
                color="green",
                linestyle="-",
                linewidth=2,
                label=f"Średnia: {result['avg']:.2f}%",
            )

            ax.fill_between(
                bit_positions,
                48,
                52,
                alpha=0.2,
                color="green",
                label="Zakres idealny (48–52%)",
            )

            ax.set_xlabel("Pozycja bitu", fontsize=12)
            ax.set_ylabel("Prawdopodobieństwo P(1) [%]", fontsize=12)
            ax.set_title(
                f"{hash_name}\nTest predykcji bitów",
                fontsize=14,
                fontweight="bold",
            )
            ax.set_ylim([45, 55])
            ax.legend()
            ax.grid(True, alpha=0.3)

            stats_text = (
                f"|Z| ≈ {result['z_statistic']:.2f}\n"
                f"SD = ±{result['std']:.2f}%\n"
                f"Min = {result['min']:.2f}%\n"
                f"Max = {result['max']:.2f}%"
            )
            ax.text(
                0.02,
                0.98,
                stats_text,
                transform=ax.transAxes,
                verticalalignment="top",
                bbox=dict(
                    boxstyle="round",
                    facecolor="wheat",
                    alpha=0.5,
                ),
                fontsize=10,
            )

        plt.tight_layout()

        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches="tight")
            print(f"\nWykres zapisany: {save_path}")

    # ------------------- Wykresy: test serii ------------------------ #

    def plot_series_results(self, results: List[Dict], save_path: Optional[str] = None) -> None:
        """Wykres statystyk Z dla testu serii."""
        fig, axes = plt.subplots(
            1, len(results), figsize=(8 * len(results), 5)
        )

        if len(results) == 1:
            axes = [axes]

        for idx, result in enumerate(results):
            ax = axes[idx]
            z_stats = result["z_statistics"]
            hash_name = result["hash_name"]
            sample_numbers = np.arange(len(z_stats))

            ax.scatter(
                sample_numbers,
                z_stats,
                s=1,
                alpha=0.5,
                color="steelblue",
            )
            ax.axhline(
                1.96,
                color="red",
                linestyle="--",
                linewidth=2,
                label="Próg krytyczny: 1.96 (α=5%)",
            )
            ax.axhline(
                result["avg"],
                color="green",
                linestyle="-",
                linewidth=2,
                label=f"Średnia: {result['avg']:.2f}",
            )

            ax.set_xlabel("Numer próbki", fontsize=12)
            ax.set_ylabel("Statystyka Z", fontsize=12)
            ax.set_title(
                f"{hash_name}\nTest serii (Wald-Wolfowitz)",
                fontsize=14,
                fontweight="bold",
            )
            ax.set_ylim([0, 5])
            ax.legend()
            ax.grid(True, alpha=0.3)

            stats_text = (
                f"Nieudane: {result['failed_count']} "
                f"({result['fail_percent']:.2f}%)\n"
                f"SD = ±{result['std']:.2f}\n"
                f"Min Z = {result['min']:.2f}\n"
                f"Max Z = {result['max']:.2f}"
            )
            ax.text(
                0.02,
                0.98,
                stats_text,
                transform=ax.transAxes,
                verticalalignment="top",
                bbox=dict(
                    boxstyle="round",
                    facecolor="wheat",
                    alpha=0.5,
                ),
                fontsize=10,
            )

        plt.tight_layout()

        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches="tight")
            print(f"\nWykres zapisany: {save_path}")

    # ----------------- Tabela porównawcza --------------------------- #

    def generate_comparison_table(
        self,
        hamming_results: List[Dict],
        bit_results: List[Dict],
        series_results: List[Dict],
    ) -> None:
        print("\n" + "=" * 100)
        print("TABELA PORÓWNAWCZA WYNIKÓW")
        print("=" * 100)

        print(
            f"\n{'Funkcja skrótu':<20} {'Rozmiar':<10} "
            f"{'Hamming':<15} {'Predykcja':<15} {'Serie':<15}"
        )
        print(
            f"{'':20} {'[bity]':<10} "
            f"{'|Z|':<15} {'|Z|':<15} {'Fail %':<15}"
        )
        print("-" * 100)

        for i in range(len(hamming_results)):
            hash_name = hamming_results[i]["hash_name"]
            hash_size = hamming_results[i]["hash_size"]
            hamming_z = hamming_results[i]["z_statistic"]
            bit_z = bit_results[i]["z_statistic"]
            series_fail = series_results
            series_fail = series_results[i]["fail_percent"]

            print(
                f"{hash_name:<20} {hash_size:<10} "
                f"{hamming_z:<15.2f} {bit_z:<15.2f} "
                f"{series_fail:<15.2f}"
            )

        print("=" * 100)

        print("\nKRYTERIA SUKCESU:")
        print("  - Test Hamminga: |Z| < 1.96 (średnia odległość ~50%)")
        print("  - Test predykcji: |Z| < 1.96 (prawdopodobieństwo P(1) ~50%)")
        print("  - Test serii: % nieudanych < 5% (losowość)")

        print("\nRANKING (im niższe wartości, tym lepiej):")

        # Ranking Hamming
        hamming_sorted = sorted(
            hamming_results, key=lambda x: x["z_statistic"]
        )
        print("\n  Test Hamminga:")
        for i, r in enumerate(hamming_sorted, 1):
            print(
                f"    {i}. {r['hash_name']}: "
                f"|Z| ≈ {r['z_statistic']:.2f}"
            )

        # Ranking predykcji
        bit_sorted = sorted(
            bit_results, key=lambda x: x["z_statistic"]
        )
        print("\n  Test predykcji bitów:")
        for i, r in enumerate(bit_sorted, 1):
            print(
                f"    {i}. {r['hash_name']}: "
                f"|Z| ≈ {r['z_statistic']:.2f}"
            )

        # Ranking serii
        series_sorted = sorted(
            series_results, key=lambda x: x["fail_percent"]
        )
        print("\n  Test serii:")
        for i, r in enumerate(series_sorted, 1):
            print(
                f"    {i}. {r['hash_name']}: "
                f"{r['fail_percent']:.2f}% nieudanych"
            )

def main() -> None:
    """Główna funkcja programu."""
    print("=" * 80)
    print("ANALIZA FUNKCJI SKRÓTU - LABORATORIUM 3")
    print("Testy statystyczne dla SHA-2, SHA-3 i ASCON-Hash")
    print("=" * 80)

    analyzer = HashAnalyzer(num_samples=10_000, msg_len_bytes=64)

    hash_functions_to_test = [
        "SHA-256",
        "SHA-512",
        "SHA3-512",
        "ASCON-Hash",
    ]

    hamming_results: List[Dict] = []
    bit_prediction_results: List[Dict] = []
    series_results: List[Dict] = []

    for hash_name in hash_functions_to_test:
        print("\n\n" + "#" * 80)
        print(f"# Testowanie: {hash_name}")
        print("#" * 80)

        hamming_result = analyzer.test_hamming_distance(hash_name)
        hamming_results.append(hamming_result)

        bit_result = analyzer.test_bit_prediction(hash_name)
        bit_prediction_results.append(bit_result)

        series_result = analyzer.test_series(hash_name)
        series_results.append(series_result)

    print("\n\n" + "=" * 80)
    print("GENEROWANIE WYKRESÓW")
    print("=" * 80)

    analyzer.plot_hamming_results(
        hamming_results, "hamming_distance_test.png"
    )
    analyzer.plot_bit_prediction_results(
        bit_prediction_results, "bit_prediction_test.png"
    )
    analyzer.plot_series_results(
        series_results, "series_test.png"
    )

    analyzer.generate_comparison_table(
        hamming_results, bit_prediction_results, series_results
    )

    print("\n\n" + "=" * 80)
    print("ANALIZA ZAKOŃCZONA")
    print("=" * 80)


if __name__ == "__main__":
    main()