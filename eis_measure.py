import csv
import glob
import os
import sys
import time
import zipfile
from datetime import datetime

import numpy as np
import matplotlib

IN_JUPYTER = "ipykernel" in sys.modules
if not IN_JUPYTER:
    matplotlib.use("Agg")
import matplotlib.pyplot as plt

from pynq import Overlay, allocate, Clocks
import pmod_dashboard as dash


BIT_FILE = "design_wrapper2.bit"

NUM_REPEATS = 5

NUM_SAMPLES = 5000
SETTLE_SAMPLES = 100
SETTLE_SECONDS = 0.05

SWEEP_HZ = list(np.round(np.logspace(3, 5, 20)))

FCLK_MHZ = 100.0

R_CAL = None

CTRL = 0x00
PHASE_INC = 0x04
N_SAMPLES = 0x08
SETTLE = 0x0C
STATUS = 0x10

TICK_DIV = 200
VOLTS_PER_CODE = 3.3 / 4096


def load_board():
    overlay = Overlay(BIT_FILE)
    if FCLK_MHZ:
        Clocks.fclk0_mhz = FCLK_MHZ

    regs = None
    dma = None
    for name in overlay.ip_dict:
        if "myr_regs" in name:
            regs = getattr(overlay, name)
        if "dma" in name:
            dma = getattr(overlay, name)

    if regs is None or dma is None:
        raise SystemExit("Could not find myr_regs or the DMA. IP blocks found: "
                         + str(list(overlay.ip_dict)))

    clock_mhz = Clocks.fclk0_mhz
    sample_rate = clock_mhz * 1e6 / TICK_DIV
    print(f"FPGA clock: {clock_mhz:.2f} MHz -> sample rate {sample_rate / 1000:.1f} kSPS")
    if FCLK_MHZ and abs(clock_mhz - FCLK_MHZ) > 0.5:
        print(f"  Warning: asked for {FCLK_MHZ} MHz but the board is running at {clock_mhz:.2f} MHz.")
    return regs, dma, sample_rate


def set_frequency(regs, sample_rate, freq_hz):
    phase_inc = int(round(freq_hz * 2**32 / sample_rate))
    regs.write(PHASE_INC, phase_inc)
    actual_freq = phase_inc * sample_rate / 2**32
    return actual_freq


def capture(regs, dma):
    regs.write(N_SAMPLES, NUM_SAMPLES)
    regs.write(SETTLE, SETTLE_SAMPLES)

    buffer = allocate(shape=(NUM_SAMPLES,), dtype=np.uint32)
    dma.recvchannel.transfer(buffer)
    regs.write(CTRL, 0)
    regs.write(CTRL, 1)
    regs.write(CTRL, 0)

    start = time.time()
    while not dma.recvchannel.idle:
        if time.time() - start > 3:
            print("  ERROR: capture timed out. STATUS =", hex(regs.read(STATUS)))
            buffer.freebuffer()
            return None, None

    words = np.array(buffer)
    buffer.freebuffer()

    ch0 = (words & 0xFFF) * VOLTS_PER_CODE
    ch1 = ((words >> 16) & 0xFFF) * VOLTS_PER_CODE
    return ch0, ch1


def measure(regs, dma, sample_rate, freq_hz):
    actual_freq = set_frequency(regs, sample_rate, freq_hz)
    time.sleep(SETTLE_SECONDS)
    ch0, ch1 = capture(regs, dma)
    return ch0, ch1, actual_freq


def ask_frequencies(sample_rate):
    max_freq = sample_rate / 5
    print(f"Sample rate is {sample_rate / 1000:.1f} kSPS, "
          f"so frequencies up to about {max_freq / 1000:.0f} kHz work well.")

    while True:
        text = input("Frequencies in Hz (e.g. 1000, or 1000, 5k, 20k, or 'sweep'): ")
        text = text.strip().lower()

        if text == "" or text == "s" or text == "sweep":
            return SWEEP_HZ

        text = text.replace(" ", "")
        parts = text.split(",")
        freqs = []
        bad_input = False
        for p in parts:
            if p == "":
                continue
            p = p.replace("k", "e3")
            try:
                freqs.append(float(p))
            except ValueError:
                bad_input = True
                break
        if bad_input:
            print("  Couldn't read that. Use numbers separated by commas, e.g. 1000, 5k, 20k")
            continue

        if len(freqs) == 0 or min(freqs) <= 0:
            print("  Frequencies must be positive numbers.")
            continue

        too_high = []
        for f in freqs:
            if f > max_freq:
                too_high.append(f"{f:g} Hz")
        if len(too_high) > 0:
            print("  Note: these will have few samples per cycle:", ", ".join(too_high))

        freqs.sort()
        return freqs


def ask_repeats():
    while True:
        text = input(f"How many sweeps? (Enter for {NUM_REPEATS}): ").strip()
        if text == "":
            return NUM_REPEATS
        if text.isdigit() and int(text) >= 1:
            return int(text)
        print("  Please type a whole number, e.g. 3 or 5")


def run_sweep(regs, dma, sample_rate, freqs, tag):
    actual_freqs = []
    Z = []
    raw_files = []
    for f in freqs:
        ch0, ch1, actual = measure(regs, dma, sample_rate, f)
        actual_freqs.append(actual)
        if ch0 is None:
            print(f"    {f:>9.0f} Hz: capture failed, skipped")
            Z.append(np.nan)
            continue
        raw_file = f"sweep_{tag}_{int(round(actual))}Hz.csv"
        dash.save_capture_csv(ch0, ch1, sample_rate, raw_file)
        raw_files.append(raw_file)
        result = dash.impedance_from_capture(ch0, ch1, sample_rate)
        Z.append(result["z"])
    return np.array(actual_freqs), np.array(Z, dtype=complex), raw_files


def save_impedance_table(path, freqs, Z_runs, mag_sd, phase_sd, Z_mean):
    n = len(Z_runs)
    header = ["freq_hz"]
    for k in range(1, n + 1):
        header.append(f"zmag_r{k}_ohm")
    header.append("zmag_mean_ohm")
    header.append("zmag_sd_ohm")
    header.append("zmag_cv_pct")
    for k in range(1, n + 1):
        header.append(f"phase_r{k}_deg")
    header.append("phase_mean_deg")
    header.append("phase_sd_deg")
    header.append("r_mean_ohm")
    header.append("x_mean_ohm")

    f = open(path, "w", newline="")
    writer = csv.writer(f)
    writer.writerow(header)
    for i in range(len(freqs)):
        mags = np.abs(Z_runs[:, i])
        phases = np.degrees(np.angle(Z_runs[:, i]))
        mean = Z_mean[i]

        row = [f"{freqs[i]:.2f}"]
        for m in mags:
            row.append(f"{m:.3f}")
        row.append(f"{abs(mean):.3f}")
        row.append(f"{mag_sd[i]:.3f}")
        row.append(f"{mag_sd[i] / abs(mean) * 100:.3f}")
        for p in phases:
            row.append(f"{p:.3f}")
        row.append(f"{np.degrees(np.angle(mean)):.3f}")
        row.append(f"{phase_sd[i]:.3f}")
        row.append(f"{mean.real:.3f}")
        row.append(f"{mean.imag:.3f}")
        writer.writerow(row)
    f.close()


def cole_row(label, values):
    keys = ["R0", "Rinf", "fc", "tau", "alpha", "rms_err_pct"]
    row = [label]
    for i in range(len(keys)):
        if keys[i] == "tau":
            row.append(f"{values[i] * 1e6:.4f}")
        else:
            row.append(f"{values[i]:.4f}")
    return row


def save_cole_table(path, fits, stats, mean_fit):
    keys = ["R0", "Rinf", "fc", "tau", "alpha", "rms_err_pct"]
    f = open(path, "w", newline="")
    writer = csv.writer(f)
    writer.writerow(["sweep", "R0_ohm", "Rinf_ohm", "fc_hz", "tau_us", "alpha", "fit_error_pct"])

    for k in range(len(fits)):
        fit = fits[k]
        label = f"r{k + 1}"
        if fit.get("ok"):
            values = []
            for key in keys:
                values.append(fit[key])
            writer.writerow(cole_row(label, values))
        else:
            writer.writerow([label, "fit failed"])

    means = []
    sds = []
    cv_row = ["cv_pct"]
    for key in keys:
        means.append(stats[key]["mean"])
        sds.append(stats[key]["sd"])
        cv_row.append(f"{stats[key]['cv_pct']:.3f}")
    writer.writerow(cole_row("mean", means))
    writer.writerow(cole_row("sd", sds))
    writer.writerow(cv_row)

    if mean_fit.get("ok"):
        values = []
        for key in keys:
            values.append(mean_fit[key])
        writer.writerow(cole_row("fit_of_average", values))
    f.close()


def write_readme(path, name, sample_rate, freqs, n_repeats):
    if R_CAL:
        cal_text = R_CAL
    else:
        cal_text = "none"
    date_text = datetime.now().strftime("%Y-%m-%d %H:%M")

    f = open(path, "w")
    f.write(f"EIS run: {name}\n")
    f.write(f"Date: {date_text}\n")
    f.write(f"Sweeps: {n_repeats}\n")
    f.write(f"Frequencies: {len(freqs)}, from {min(freqs):.0f} Hz to {max(freqs):.0f} Hz\n")
    f.write(f"Sample rate: {sample_rate:.0f} samples/s, {NUM_SAMPLES} samples per frequency\n")
    f.write(f"Calibration resistor: {cal_text}\n\n")
    f.write("results/  impedance_<name>.csv  |Z| and phase per frequency for every sweep, plus mean, SD and CV\n")
    f.write("          cole_<name>.csv       Cole-Cole values per sweep, plus mean, SD, CV and the fit of the average\n")
    f.write("plots/    dashboard images\n")
    f.write("raw/      sweep_<name>_r<k>_<freq>Hz.csv  raw samples: time (s), ch0 (V, current), ch1 (V, voltage)\n")
    f.write("          cal_<name>_<freq>Hz.csv         calibration resistor samples (if used)\n")
    f.write("          cole_results.csv                running log of every fit on the board\n\n")
    f.write("To re-plot on a laptop: unzip the raw/ files next to pmod_dashboard.py, then\n")
    f.write(f"    python pmod_dashboard.py {name}\n")
    f.close()


def make_zip(tag, folders, run_start):
    if "plots" not in folders:
        folders["plots"] = []
    for png in glob.glob(f"*{tag}*.png"):
        if os.path.getmtime(png) >= run_start:
            folders["plots"].append(png)
    if os.path.exists("cole_results.csv"):
        if "raw" not in folders:
            folders["raw"] = []
        folders["raw"].append("cole_results.csv")

    time_text = datetime.now().strftime("%Y%m%d_%H%M%S")
    zip_name = f"{tag}_{time_text}.zip"
    z = zipfile.ZipFile(zip_name, "w", zipfile.ZIP_DEFLATED)
    for folder in folders:
        added = []
        for path in folders[folder]:
            if path in added:
                continue
            added.append(path)
            if os.path.exists(path):
                if folder == "":
                    name_in_zip = path
                else:
                    name_in_zip = folder + "/" + os.path.basename(path)
                z.write(path, name_in_zip)
    z.close()

    print(f"\nAll data from this run saved to: {os.path.abspath(zip_name)}")
    if IN_JUPYTER:
        from IPython.display import FileLink, display
        display(FileLink(zip_name))
    return zip_name


def main():
    print("=" * 64)
    print("EIS measurement")
    print("=" * 64)

    regs, dma, sample_rate = load_board()
    print(f"Bitstream loaded. Max current with the sample shorted: "
          f"{dash.MAX_CURRENT_UA_RMS:.0f} uA rms.\n")

    name = dash.ask_name("Who or what is being measured? (name or nickname): ")
    tag = dash.safe_name(name)
    freqs = ask_frequencies(sample_rate)
    run_start = time.time()

    if len(freqs) == 1:
        ch0, ch1, actual = measure(regs, dma, sample_rate, freqs[0])
        if ch0 is None:
            raise SystemExit("Capture failed.")
        raw_file = f"sweep_{tag}_{int(round(actual))}Hz.csv"
        dash.save_capture_csv(ch0, ch1, sample_rate, raw_file)
        dash.EXPECTED_FREQ_HZ = freqs[0]
        dash.show_dashboard(ch0, ch1, sample_rate, name=name, save=True)
        if IN_JUPYTER:
            plt.show()
        plt.close("all")
        make_zip(tag, {"raw": [raw_file]}, run_start)
        return

    n_repeats = ask_repeats()
    raw_files = []
    Z_runs = []
    for k in range(1, n_repeats + 1):
        start = time.time()
        print(f"\nSweep {k} of {n_repeats} ({len(freqs)} frequencies)...")
        actual_freqs, Z, files = run_sweep(regs, dma, sample_rate, freqs, f"{tag}_r{k}")
        Z_runs.append(Z)
        raw_files = raw_files + files
        points_ok = np.sum(~np.isnan(Z))
        print(f"  done: {points_ok} of {len(freqs)} points in {time.time() - start:.1f} s")
    Z_runs = np.array(Z_runs)

    if np.all(np.isnan(Z_runs)):
        raise SystemExit("No captures succeeded.")

    if R_CAL:
        input(f"\nSwap in the {R_CAL:.0f} ohm calibration resistor, then press Enter...")
        cal_captures = []
        for f in freqs:
            ch0, ch1, actual = measure(regs, dma, sample_rate, f)
            if ch0 is not None:
                cal_captures.append((ch0, ch1, sample_rate))
                cal_file = f"cal_{tag}_{int(round(actual))}Hz.csv"
                dash.save_capture_csv(ch0, ch1, sample_rate, cal_file)
                raw_files.append(cal_file)
        Z_runs = Z_runs * dash.calibration_factors(actual_freqs, cal_captures, R_CAL)

    print()
    result = dash.show_repeats(name, actual_freqs, Z_runs, save=True)
    plt.close("all")

    table_file = f"impedance_{tag}.csv"
    save_impedance_table(table_file, actual_freqs, Z_runs, result["mag_sd"],
                         result["phase_sd"], result["Z_mean"])
    cole_file = f"cole_{tag}.csv"
    save_cole_table(cole_file, result["fits"], result["stats"], result["mean_fit"])
    readme_file = f"README_{tag}.txt"
    write_readme(readme_file, name, sample_rate, actual_freqs, n_repeats)

    folders = {"": [readme_file], "results": [table_file, cole_file], "raw": raw_files}
    make_zip(tag, folders, run_start)


if __name__ == "__main__":
    main()
