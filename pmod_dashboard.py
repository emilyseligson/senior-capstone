"""
pmod_dashboard.py

Impedance math, Cole-Cole fit and plots for our EIS board. eis_measure.py
imports this file, but it doesn't need the board, so we can also use it on a
laptop to re-plot data we already downloaded:

    python pmod_dashboard.py mock                          re-plot one run
    python pmod_dashboard.py banana_healthy banana_bruised   compare runs

or in a notebook:

    import pmod_dashboard as dash
    dash.replot("mock")
    dash.compare(["banana_healthy", "banana_bruised"])

Unzip the download into the same folder first. Runs with several sweeps
(sweep_<name>_r1_..., _r2_, ...) are averaged automatically.
"""

import csv
import glob
import os
import re
import sys
from datetime import datetime

import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import least_squares


# ---------------- Circuit values ----------------

R_REF = 1000.0       # R7, the resistor we measure the current across (ohms)
R_SERIES = 10000.0   # current-limiting resistor between the DAC and the sample (ohms)
GAIN_I = 9.9         # gain of U2 (INA128 across R7, ADC channel 0)
GAIN_V = 9.9         # gain of U1 (INA128 across the inner electrodes, ADC channel 1)

EXPECTED_VPP = 2.0          # DAC output, peak to peak (volts)
EXPECTED_CENTER_V = 1.65    # ADC signals sit on the 1.65 V reference
EXPECTED_FREQ_HZ = 1000     # eis_measure.py sets this for single-frequency checks
ADC_LSB = 3.3 / 4096        # volts per ADC code

# Worst case current: the full DAC swing with the electrodes shorted together
MAX_CURRENT_UA_RMS = (EXPECTED_VPP / 2 / np.sqrt(2)) / (R_SERIES + R_REF) * 1e6

# Mock skin load: R8 in series with (R6 parallel C3). Runs with "mock" in the
# name are compared against these values.
MOCK_RS = 100.0      # R8 (ohms)
MOCK_RP = 1000.0     # R6 (ohms)
MOCK_C = 100e-9      # C3 (farads)

# Plot colors
BLUE = "#2F5D8A"
PINK = "#D4537E"
GRAY = "#8A94A0"
RUN_COLORS = [BLUE, PINK, "#5A8FC2", "#E38AAA"]   # for comparing several runs

IN_JUPYTER = "ipykernel" in sys.modules
LOG_FILE = "cole_results.csv"


# ---------------- Small helpers ----------------

def ask_name(prompt):
    """Ask for a run name until we get something that isn't blank."""
    while True:
        name = input(prompt).strip()
        if name:
            return name
        print("  Please type a name, e.g. mock_1 or banana_healthy_1")


def safe_name(name):
    """Turn a run name into something safe for file names (letters, numbers, - and _)."""
    return re.sub(r"[^A-Za-z0-9_-]+", "_", name).strip("_") or "run"


def save_capture_csv(ch0, ch1, sample_rate, path):
    """Save one capture as time, ch0, ch1 (seconds and volts)."""
    t = np.arange(len(ch0)) / sample_rate
    np.savetxt(path, np.column_stack([t, ch0, ch1]), delimiter=",",
               header="time_s,ch0_v,ch1_v", comments="")


def load_capture_csv(path):
    """Read a capture saved by save_capture_csv. Returns (ch0, ch1, sample_rate)."""
    with open(path) as f:
        has_header = f.readline()[0].isalpha()
    data = np.loadtxt(path, delimiter=",", skiprows=1 if has_header else 0)
    t, ch0, ch1 = data[:, 0], data[:, 1], data[:, 2]
    sample_rate = 1.0 / np.mean(np.diff(t))
    return ch0, ch1, sample_rate


def mock_impedance(freq_hz):
    """Expected impedance of the mock skin load at the given frequencies."""
    w = 2 * np.pi * np.asarray(freq_hz, dtype=float)
    return MOCK_RS + MOCK_RP / (1 + 1j * w * MOCK_RP * MOCK_C)


# ---------------- Signal analysis ----------------

def find_frequency(volts, sample_rate):
    """Find the sine frequency from the biggest peak in the spectrum."""
    x = (volts - volts.mean()) * np.hanning(len(volts))
    spectrum = np.abs(np.fft.rfft(x))
    freqs = np.fft.rfftfreq(len(volts), 1 / sample_rate)
    spectrum[freqs < 50] = 0          # ignore DC and slow drift

    k = int(np.argmax(spectrum))
    # Refine between FFT bins by fitting a parabola through the peak
    if 0 < k < len(spectrum) - 1:
        a, b, c = spectrum[k - 1], spectrum[k], spectrum[k + 1]
        k = k + 0.5 * (a - c) / (a - 2 * b + c)
    return k * sample_rate / len(volts)


def fit_sine(volts, sample_rate, freq):
    """Least-squares fit of offset + slow drift + sine at a known frequency.

    The sine and cosine coefficients are the in-phase (I) and quadrature (Q)
    parts. Returns amplitude (volts, peak), phase (degrees) and noise (volts rms).
    """
    t = np.arange(len(volts)) / sample_rate
    A = np.column_stack([np.ones_like(t), t,
                         np.sin(2 * np.pi * freq * t),
                         np.cos(2 * np.pi * freq * t)])
    coef, *_ = np.linalg.lstsq(A, volts, rcond=None)
    amp = np.hypot(coef[2], coef[3])                   # sqrt(I^2 + Q^2)
    phase = np.degrees(np.arctan2(coef[3], coef[2]))   # atan2(Q, I)
    noise = np.std(volts - A @ coef)
    return amp, phase, noise


def analyze_channel(volts, sample_rate, freq):
    amp, phase, noise = fit_sine(volts, sample_rate, freq)
    return {
        "center": volts.mean(),
        "vpp": 2 * amp,
        "amp": amp,
        "phase": phase,
        "noise_rms": noise,
        "codes_used": int(round((volts.max() - volts.min()) / ADC_LSB)) + 1,
        "clipping": volts.max() > 3.25 or volts.min() < 0.05,
    }


def impedance_from_capture(ch0, ch1, sample_rate):
    """Impedance of the sample from one capture.

    ch0 is the voltage across R7 (so it tells us the current) and ch1 is the
    voltage across the inner electrodes. After dividing out the amplifier gains:
        current = V_R7 / R_REF
        |Z|     = V_sample / current
        phase   = phase(ch1) - phase(ch0)
    """
    # The voltage channel is usually the cleaner one, so we take the frequency from it
    freq = find_frequency(ch1, sample_rate)
    c0 = analyze_channel(ch0, sample_rate, freq)
    c1 = analyze_channel(ch1, sample_rate, freq)

    v_r7 = c0["amp"] / GAIN_I          # volts across R7 (peak)
    v_sample = c1["amp"] / GAIN_V      # volts across the sample (peak)
    i_peak = v_r7 / R_REF

    mag = v_sample / i_peak if i_peak > 0 else float("nan")
    phase = (c1["phase"] - c0["phase"] + 180) % 360 - 180

    return {
        "freq": freq,
        "mag": mag,
        "phase": phase,
        "z": mag * np.exp(1j * np.radians(phase)),
        "i_rms_ua": i_peak / np.sqrt(2) * 1e6,
        "ch0": c0,
        "ch1": c1,
    }


# ---------------- Cole-Cole model ----------------

def cole(f, R0, Rinf, fc, alpha):
    """Cole-Cole impedance: Z = Rinf + (R0 - Rinf) / (1 + (j f / fc)^alpha)."""
    return Rinf + (R0 - Rinf) / (1 + (1j * f / fc) ** alpha)


def fit_cole(freqs, Z):
    """Fit the Cole-Cole model to measured complex impedance.

    We fit four numbers (Rinf, R0 - Rinf, log10(fc), alpha) with weighted
    least squares. Weighting by 1/|Z| makes every point count about the same,
    so the large low-frequency values don't drown out the rest.
    Returns a dict with the parameters, their uncertainties and the fit error.
    """
    freqs = np.asarray(freqs, dtype=float)
    Z = np.asarray(Z, dtype=complex)
    if len(freqs) < 5:
        return {"ok": False, "reason": "needs at least 5 frequencies"}

    w = 1 / np.abs(Z)

    def residuals(p):
        Rinf, dR, logfc, alpha = p
        err = (cole(freqs, Rinf + dR, Rinf, 10 ** logfc, alpha) - Z) * w
        return np.concatenate([err.real, err.imag])

    # Starting guess: R at the highest and lowest frequencies, and fc where
    # the reactance is largest
    Rinf0 = max(Z.real[np.argmax(freqs)] * 0.8, 1.0)
    R00 = max(Z.real[np.argmin(freqs)] * 1.2, Rinf0 * 1.5)
    fc0 = freqs[np.argmax(-Z.imag)]
    p0 = [Rinf0, R00 - Rinf0, np.log10(fc0), 0.8]
    lo = [0, 0, np.log10(freqs.min() / 100), 0.3]
    hi = [np.inf, np.inf, np.log10(freqs.max() * 100), 1.0]

    r = least_squares(residuals, p0, bounds=(lo, hi))
    Rinf, dR, logfc, alpha = r.x
    R0, fc = Rinf + dR, 10 ** logfc

    # Uncertainties (1 sigma) from the fit's Jacobian
    dof = max(len(r.fun) - 4, 1)
    try:
        cov = np.linalg.inv(r.jac.T @ r.jac) * (r.fun @ r.fun) / dof
        sd = np.sqrt(np.diag(cov))
        sd_R0 = np.sqrt(cov[0, 0] + cov[1, 1] + 2 * cov[0, 1])
        sd_fc = fc * np.log(10) * sd[2]
    except np.linalg.LinAlgError:
        sd, sd_R0, sd_fc = [np.nan] * 4, np.nan, np.nan

    Zfit = cole(freqs, R0, Rinf, fc, alpha)
    rms_err_pct = np.sqrt(np.mean(np.abs(Zfit - Z) ** 2 / np.abs(Z) ** 2)) * 100

    return {"ok": True, "R0": R0, "Rinf": Rinf, "fc": fc, "alpha": alpha,
            "tau": 1 / (2 * np.pi * fc), "rms_err_pct": rms_err_pct,
            "sd": {"R0": sd_R0, "Rinf": sd[0], "fc": sd_fc, "alpha": sd[3]}}


# ---------------- Single-frequency dashboard ----------------

def check(label, ok):
    return f"{'PASS' if ok else 'FAIL'}  {label}"


def show_dashboard(ch0=None, ch1=None, sample_rate=None, name="", csv_path=None, save=True):
    """Check one capture: waveforms, signal quality and impedance at one frequency."""
    if ch0 is None:
        ch0, ch1, sample_rate = load_capture_csv(csv_path)

    z = impedance_from_capture(ch0, ch1, sample_rate)
    c0, c1 = z["ch0"], z["ch1"]

    # ---- text summary ----
    print("=" * 64)
    print(f"DASHBOARD FOR {name.upper()}")
    print(f"Sample rate {sample_rate / 1000:.1f} kS/s   {len(ch0)} samples   "
          f"{len(ch0) / sample_rate * 1000:.2f} ms")
    print("=" * 64)
    for label, c in (("ch0 (current)", c0), ("ch1 (voltage)", c1)):
        print(f"{label}: center {c['center']:.3f} V | Vpp {c['vpp'] * 1000:7.1f} mV | "
              f"noise {c['noise_rms'] * 1000:.2f} mV rms | {c['codes_used']} ADC codes")
    print("-" * 64)
    print(f"Frequency {z['freq']:.1f} Hz   current {z['i_rms_ua']:.1f} uA rms "
          f"(ceiling {MAX_CURRENT_UA_RMS:.1f})")
    print(f"|Z| = {z['mag']:.1f} ohm, phase = {z['phase']:+.1f} deg   "
          f"(R = {z['z'].real:.1f}, X = {z['z'].imag:.1f} ohm)")
    if "mock" in name.lower():
        zm = mock_impedance(z["freq"])
        print(f"   mock load expected: |Z| = {abs(zm):.1f} ohm, "
              f"phase = {np.degrees(np.angle(zm)):+.1f} deg")
    print("-" * 64)
    print(check(f"frequency within 2% of {EXPECTED_FREQ_HZ} Hz",
                abs(z["freq"] - EXPECTED_FREQ_HZ) < 0.02 * EXPECTED_FREQ_HZ))
    for label, c in (("ch0", c0), ("ch1", c1)):
        print(check(f"{label} big enough to measure (20+ ADC codes)", c["codes_used"] >= 20))
        print(check(f"{label} not clipping", not c["clipping"]))
        print(check(f"{label} centered near {EXPECTED_CENTER_V} V",
                    abs(c["center"] - EXPECTED_CENTER_V) < 0.15))
    print(check(f"current below {MAX_CURRENT_UA_RMS:.0f} uA rms",
                z["i_rms_ua"] < MAX_CURRENT_UA_RMS))

    # ---- plots ----
    t_ms = np.arange(len(ch0)) / sample_rate * 1000
    show = t_ms <= min(3 * 1000 / max(z["freq"], 1), t_ms[-1])   # about 3 cycles

    fig, ax = plt.subplots(1, 3, figsize=(15, 4.5))
    fig.suptitle(f"{name}: {z['freq']:.0f} Hz, |Z| = {z['mag']:.0f} Ω, "
                 f"phase {z['phase']:+.1f}°", fontsize=13)

    a = ax[0]
    a.plot(t_ms[show], ch0[show], color=BLUE, label="ch0: current")
    a.plot(t_ms[show], ch1[show], color=PINK, label="ch1: voltage")
    a.set(title="Raw waveforms", xlabel="Time (ms)", ylabel="Volts")
    a.legend(); a.grid(alpha=0.3)

    a = ax[1]
    a.plot(t_ms[show], (ch0[show] - c0["center"]) / max(c0["amp"], 1e-12), color=BLUE, label="ch0")
    a.plot(t_ms[show], (ch1[show] - c1["center"]) / max(c1["amp"], 1e-12), color=PINK, label="ch1")
    a.set(title=f"Same size, to compare phase (shift {z['phase']:+.1f}°)",
          xlabel="Time (ms)", ylabel="Normalized")
    a.legend(); a.grid(alpha=0.3)

    a = ax[2]
    for volts, color, label in ((ch0, BLUE, "ch0"), (ch1, PINK, "ch1")):
        spec = np.abs(np.fft.rfft((volts - volts.mean()) * np.hanning(len(volts))))
        f_axis = np.fft.rfftfreq(len(volts), 1 / sample_rate)
        a.semilogy(f_axis / 1000, spec + 1e-9, color=color, label=label)
    a.set(title="Spectrum", xlabel="Frequency (kHz)", ylabel="Magnitude",
          xlim=(0, min(sample_rate / 2000, 10 * z["freq"] / 1000)))
    a.legend(); a.grid(alpha=0.3)

    fig.tight_layout()
    if save:
        _save_figure(fig, name, "single")
    return z


# ---------------- Sweep dashboard ----------------

def calibration_factors(freqs, cal_captures, r_cal):
    """Correction factor at each frequency from the calibration resistor sweep.

    Measured Z on a known resistor should be exactly r_cal at 0 degrees, so
    r_cal / Z_measured fixes the circuit's own gain and phase error.
    """
    cal = [impedance_from_capture(*c) for c in cal_captures]
    cal_f = np.array([c["freq"] for c in cal])
    cal_z = np.array([c["z"] for c in cal])
    # Pair each sweep frequency with the closest calibration frequency
    idx = [int(np.argmin(np.abs(cal_f - f))) for f in freqs]
    return r_cal / cal_z[idx]


def show_sweep(captures, cal_captures=None, r_cal=None, name="", save=True):
    """Impedance spectrum and Cole-Cole fit for a sweep.

    captures is a list of (ch0, ch1, sample_rate), one per frequency.
    Returns a dict with the frequencies, impedance and Cole-Cole fit.
    """
    points = [impedance_from_capture(*c) for c in captures]
    order = np.argsort([p["freq"] for p in points])
    points = [points[i] for i in order]
    freqs = np.array([p["freq"] for p in points])
    Z = np.array([p["z"] for p in points])
    currents = np.array([p["i_rms_ua"] for p in points])
    sample_rate = captures[0][2]

    # Flag points we shouldn't fully trust
    flags = []
    for p in points:
        f = []
        if p["ch0"]["clipping"] or p["ch1"]["clipping"]:
            f.append("clipping")
        if min(p["ch0"]["codes_used"], p["ch1"]["codes_used"]) < 20:
            f.append("small signal")
        if sample_rate / p["freq"] < 5:
            f.append("few samples/cycle")
        flags.append(", ".join(f))

    calibrated = bool(cal_captures and r_cal)
    if calibrated:
        Z = Z * calibration_factors(freqs, cal_captures, r_cal)

    fit = fit_cole(freqs, Z)
    is_mock = "mock" in name.lower()

    # ---- text summary ----
    print("=" * 64)
    print(f"DASHBOARD FOR {name.upper()}")
    print(f"Impedance spectrum ({len(freqs)} frequencies"
          f"{', calibrated' if calibrated else ''})")
    print("=" * 64)
    print(f"{'freq Hz':>10} {'|Z| ohm':>10} {'phase':>8} {'R ohm':>10} {'X ohm':>10} {'I uA rms':>9}  flags")
    for f, z, i, flag in zip(freqs, Z, currents, flags):
        print(f"{f:10.1f} {abs(z):10.1f} {np.degrees(np.angle(z)):8.1f} "
              f"{z.real:10.1f} {z.imag:10.1f} {i:9.1f}  {flag}")
    if any("clipping" in f for f in flags):
        print("  Some points are clipping, so their |Z| and phase are wrong. Lower the DAC")
        print("  amplitude or the amplifier gain before trusting this sweep.")
    print("-" * 64)
    if fit["ok"]:
        sd = fit["sd"]
        print("Cole-Cole fit")
        print(f"  R0    = {fit['R0']:10.1f} ohm  +/- {sd['R0']:.3g}")
        print(f"  Rinf  = {fit['Rinf']:10.1f} ohm  +/- {sd['Rinf']:.3g}")
        print(f"  fc    = {fit['fc']:10.1f} Hz   +/- {sd['fc']:.3g}")
        print(f"  alpha = {fit['alpha']:10.3f}      +/- {sd['alpha']:.3g}")
        print(f"  fit RMS error = {fit['rms_err_pct']:.2f} %")
        if is_mock:
            expected = {"R0": MOCK_RS + MOCK_RP, "Rinf": MOCK_RS,
                        "fc": 1 / (2 * np.pi * MOCK_RP * MOCK_C), "alpha": 1.0}
            print("  vs mock load (expected from the parts):")
            for key, exp in expected.items():
                print(f"    {key:<5} expected {exp:9.1f}   got {fit[key]:9.1f}   "
                      f"({(fit[key] - exp) / exp * 100:+.1f} %)")
        log_fit(name, fit, len(freqs))
    else:
        print(f"Cole-Cole fit skipped: {fit['reason']}")
    print("-" * 64)

    # ---- plots ----
    fig = _sweep_figure([(name, freqs, Z, fit)], show_mock=is_mock,
                        title=f"{name}: impedance spectrum and Cole-Cole fit")
    if save:
        _save_figure(fig, name, "sweep")
    if IN_JUPYTER:
        plt.show()

    return {"freqs": freqs, "Z": Z, "cole": fit, "calibrated": calibrated}


def _sweep_figure(runs, show_mock=False, title=""):
    """Draw |Z|, phase, the Cole-Cole plot and a results panel for one or more runs.

    runs is a list of (name, freqs, Z, fit).
    """
    fig, ax = plt.subplots(2, 2, figsize=(13, 9.5))
    fig.suptitle(title, fontsize=14)
    a_mag, a_ph, a_cole, a_txt = ax[0, 0], ax[0, 1], ax[1, 0], ax[1, 1]

    f_all = np.concatenate([r[1] for r in runs])
    f_line = np.logspace(np.log10(f_all.min() / 2), np.log10(f_all.max() * 2), 300)
    single = len(runs) == 1

    for k, (name, freqs, Z, fit) in enumerate(runs):
        # One run: measured in blue, fit in pink. Several runs: one color each.
        c_meas = BLUE if single else RUN_COLORS[k % len(RUN_COLORS)]
        c_fit = PINK if single else c_meas
        label = "Measured" if single else name

        a_mag.loglog(freqs, np.abs(Z), "o", color=c_meas, ms=5, label=label)
        a_ph.semilogx(freqs, np.degrees(np.angle(Z)), "o", color=c_meas, ms=5, label=label)
        a_cole.plot(Z.real, -Z.imag, "o", color=c_meas, ms=5, label=label)

        if fit["ok"]:
            Zf = cole(f_line, fit["R0"], fit["Rinf"], fit["fc"], fit["alpha"])
            fit_label = "Cole-Cole fit" if single else None
            a_mag.loglog(f_line, np.abs(Zf), color=c_fit, lw=2, label=fit_label)
            a_ph.semilogx(f_line, np.degrees(np.angle(Zf)), color=c_fit, lw=2, label=fit_label)
            a_cole.plot(Zf.real, -Zf.imag, color=c_fit, lw=2, label=fit_label)
            # Mark the characteristic frequency on the arc
            zc = cole(fit["fc"], fit["R0"], fit["Rinf"], fit["fc"], fit["alpha"])
            a_cole.plot(zc.real, -zc.imag, "s", color=c_fit, ms=8, mfc="white", mew=2)

    if show_mock:
        Zm = mock_impedance(f_line)
        a_mag.loglog(f_line, np.abs(Zm), "--", color=GRAY, label="Expected (mock load)")
        a_ph.semilogx(f_line, np.degrees(np.angle(Zm)), "--", color=GRAY, label="Expected (mock load)")
        a_cole.plot(Zm.real, -Zm.imag, "--", color=GRAY, label="Expected (mock load)")

    a_mag.set(title="Impedance magnitude", xlabel="Frequency (Hz)", ylabel="|Z| (Ω)")
    a_ph.set(title="Impedance phase", xlabel="Frequency (Hz)", ylabel="Phase (°)")
    a_cole.set(title="Cole-Cole plot (square = fc)", xlabel="R, real part (Ω)",
               ylabel="−X, −imaginary part (Ω)")
    a_cole.set_aspect("equal", adjustable="datalim")
    for a in (a_mag, a_ph, a_cole):
        a.grid(alpha=0.3, which="both")
        a.legend(fontsize=9)

    # Results panel
    a_txt.axis("off")
    lines = []
    for name, freqs, Z, fit in runs:
        lines.append(name)
        if fit["ok"]:
            sd = fit["sd"]
            lines += [f"  R0     {fit['R0']:10.1f} Ω   ± {sd['R0']:.3g}",
                      f"  R∞     {fit['Rinf']:10.1f} Ω   ± {sd['Rinf']:.3g}",
                      f"  fc     {fit['fc']:10.1f} Hz  ± {sd['fc']:.3g}",
                      f"  α      {fit['alpha']:10.3f}     ± {sd['alpha']:.2g}",
                      f"  fit error  {fit['rms_err_pct']:.2f} %"]
        else:
            lines.append("  Cole-Cole fit skipped")
        lines.append(f"  {len(freqs)} frequencies, {freqs.min():.0f} Hz to {freqs.max() / 1000:.0f} kHz")
        lines.append("")
    if len(runs) == 2 and all(r[3]["ok"] for r in runs):
        first, second = runs[0][3], runs[1][3]
        lines.append(f"Change from {runs[0][0]} to {runs[1][0]}:")
        for key, label in (("R0", "R0"), ("Rinf", "R∞"), ("fc", "fc"), ("alpha", "α")):
            lines.append(f"  {label:<6} {(second[key] - first[key]) / first[key] * 100:+.1f} %")
    a_txt.text(0.02, 0.98, "\n".join(lines), va="top", family="monospace", fontsize=10.5)
    a_txt.set_title("Fitted Cole-Cole parameters", loc="left")

    fig.tight_layout()
    return fig


def _save_figure(fig, name, kind):
    path = f"dashboard_{safe_name(name)}_{kind}_{datetime.now():%Y%m%d_%H%M%S}.png"
    fig.savefig(path, dpi=150)
    print(f"Saved picture: {os.path.abspath(path)}")


def log_fit(name, fit, n_freqs, quiet=False):
    """Add this run's Cole-Cole values to a running log (one row per run)."""
    new_file = not os.path.exists(LOG_FILE)
    with open(LOG_FILE, "a", newline="") as f:
        writer = csv.writer(f)
        if new_file:
            writer.writerow(["time", "name", "R0_ohm", "Rinf_ohm", "fc_hz", "alpha",
                             "fit_error_pct", "n_freqs"])
        writer.writerow([f"{datetime.now():%Y-%m-%d %H:%M:%S}", name, f"{fit['R0']:.2f}",
                         f"{fit['Rinf']:.2f}", f"{fit['fc']:.2f}", f"{fit['alpha']:.4f}",
                         f"{fit['rms_err_pct']:.3f}", n_freqs])
    if not quiet:
        print(f"Added to log: {os.path.abspath(LOG_FILE)}")


# ---------------- Repeated sweeps (average and spread) ----------------

PARAMS = [("R0", "R0", "Ω"), ("Rinf", "R∞", "Ω"), ("fc", "fc", "Hz"), ("alpha", "α", "")]


def mock_expected():
    """Cole-Cole values the mock skin load should give, worked out from its parts."""
    return {"R0": MOCK_RS + MOCK_RP, "Rinf": MOCK_RS,
            "fc": 1 / (2 * np.pi * MOCK_RP * MOCK_C), "alpha": 1.0}


def fit_stats(fits):
    """Mean, standard deviation and coefficient of variation of each Cole-Cole value.

    The CV (standard deviation / mean) is our repeatability number.
    """
    good = [f for f in fits if f.get("ok")]
    stats = {}
    for key in ("R0", "Rinf", "fc", "tau", "alpha", "rms_err_pct"):
        vals = np.array([f[key] for f in good])
        mean = vals.mean() if len(vals) else np.nan
        sd = vals.std(ddof=1) if len(vals) > 1 else np.nan
        stats[key] = {"mean": mean, "sd": sd, "cv_pct": sd / mean * 100 if mean else np.nan}
    stats["n"] = len(good)
    return stats


def show_repeats(name, freqs, Z_runs, save=True, log=True):
    """Dashboard for several sweeps of the same sample.

    freqs  : the sweep frequencies (Hz)
    Z_runs : complex impedance, one row per sweep and one column per frequency
             (use nan for a point that failed)

    Each sweep gets its own Cole-Cole fit. We report the mean, standard deviation
    and CV of those fits (how repeatable the measurement is), and also fit the
    averaged spectrum, which is the curve we show.
    """
    freqs = np.asarray(freqs, dtype=float)
    Z_runs = np.atleast_2d(np.asarray(Z_runs, dtype=complex))
    n_runs = len(Z_runs)

    # Average the real and imaginary parts separately at each frequency
    Z_mean = np.nanmean(Z_runs.real, axis=0) + 1j * np.nanmean(Z_runs.imag, axis=0)
    mag = np.abs(Z_runs)
    phase = np.degrees(np.angle(Z_runs))
    mag_sd = np.nanstd(mag, axis=0, ddof=1) if n_runs > 1 else np.full(len(freqs), np.nan)
    phase_sd = np.nanstd(phase, axis=0, ddof=1) if n_runs > 1 else np.full(len(freqs), np.nan)

    fits = [fit_cole(freqs[~np.isnan(z)], z[~np.isnan(z)]) for z in Z_runs]
    stats = fit_stats(fits)
    mean_fit = fit_cole(freqs, Z_mean)
    is_mock = "mock" in name.lower()

    # ---- text summary ----
    print("=" * 72)
    print(f"DASHBOARD FOR {name.upper()}: {n_runs} sweeps, {len(freqs)} frequencies")
    print("=" * 72)
    print(f"{'freq Hz':>10} {'|Z| mean':>10} {'|Z| sd':>9} {'CV %':>6} {'phase':>8} {'sd':>5}")
    for i, f in enumerate(freqs):
        cv = mag_sd[i] / np.abs(Z_mean[i]) * 100
        print(f"{f:10.1f} {np.abs(Z_mean[i]):10.1f} {mag_sd[i]:9.1f} {cv:6.2f} "
              f"{np.degrees(np.angle(Z_mean[i])):8.1f} {phase_sd[i]:5.2f}")
    print("-" * 72)
    print("Cole-Cole fit of each sweep")
    print(f"{'sweep':>7} {'R0 ohm':>10} {'Rinf ohm':>10} {'fc Hz':>9} {'alpha':>7} {'err %':>6}")
    for k, fit in enumerate(fits, start=1):
        if fit.get("ok"):
            print(f"{k:>7} {fit['R0']:10.1f} {fit['Rinf']:10.1f} {fit['fc']:9.1f} "
                  f"{fit['alpha']:7.3f} {fit['rms_err_pct']:6.2f}")
        else:
            print(f"{k:>7}   fit failed")
    print(f"{'mean':>7} " + " ".join(f"{stats[k]['mean']:{w}.{d}f}" for k, w, d in
                                      (("R0", 10, 1), ("Rinf", 10, 1), ("fc", 9, 1), ("alpha", 7, 3), ("rms_err_pct", 6, 2))))
    print(f"{'sd':>7} " + " ".join(f"{stats[k]['sd']:{w}.{d}f}" for k, w, d in
                                    (("R0", 10, 1), ("Rinf", 10, 1), ("fc", 9, 1), ("alpha", 7, 3), ("rms_err_pct", 6, 2))))
    print(f"{'CV %':>7} " + " ".join(f"{stats[k]['cv_pct']:{w}.2f}" for k, w in
                                      (("R0", 10), ("Rinf", 10), ("fc", 9), ("alpha", 7))))
    if is_mock:
        print("  vs mock load (expected from the parts):")
        for key, exp in mock_expected().items():
            got = stats[key]["mean"]
            print(f"    {key:<5} expected {exp:9.1f}   mean {got:9.1f}   ({(got - exp) / exp * 100:+.1f} %)")
    print("-" * 72)

    if log:
        for k, fit in enumerate(fits, start=1):
            if fit.get("ok"):
                log_fit(f"{name}_r{k}", fit, len(freqs), quiet=True)
        print(f"Added {stats['n']} fits to the log: {os.path.abspath(LOG_FILE)}")

    fig = _repeat_figure(name, freqs, Z_runs, Z_mean, mag_sd, phase_sd, mean_fit, stats, is_mock)
    if save:
        _save_figure(fig, name, "average")
    if IN_JUPYTER:
        plt.show()

    return {"freqs": freqs, "Z_runs": Z_runs, "Z_mean": Z_mean, "mag_sd": mag_sd,
            "phase_sd": phase_sd, "fits": fits, "stats": stats, "mean_fit": mean_fit}


def _repeat_figure(name, freqs, Z_runs, Z_mean, mag_sd, phase_sd, mean_fit, stats, is_mock):
    """|Z|, phase and Cole-Cole plots with every sweep faint and the average on top."""
    fig, ax = plt.subplots(2, 2, figsize=(13, 9.5))
    fig.suptitle(f"{name}: average of {len(Z_runs)} sweeps", fontsize=14)
    a_mag, a_ph, a_cole, a_txt = ax[0, 0], ax[0, 1], ax[1, 0], ax[1, 1]
    f_line = np.logspace(np.log10(freqs.min() / 2), np.log10(freqs.max() * 2), 300)

    # Each sweep as small faint points
    for k, Z in enumerate(Z_runs):
        label = "Each sweep" if k == 0 else None
        a_mag.loglog(freqs, np.abs(Z), ".", color=BLUE, alpha=0.3, label=label)
        a_ph.semilogx(freqs, np.degrees(np.angle(Z)), ".", color=BLUE, alpha=0.3, label=label)
        a_cole.plot(Z.real, -Z.imag, ".", color=BLUE, alpha=0.3, label=label)

    # The average, with error bars of one standard deviation
    a_mag.errorbar(freqs, np.abs(Z_mean), yerr=mag_sd, fmt="o", color=BLUE, ms=5, capsize=3, label="Average ± SD")
    a_ph.errorbar(freqs, np.degrees(np.angle(Z_mean)), yerr=phase_sd, fmt="o", color=BLUE, ms=5, capsize=3, label="Average ± SD")
    a_mag.set_xscale("log"); a_mag.set_yscale("log"); a_ph.set_xscale("log")
    a_cole.plot(Z_mean.real, -Z_mean.imag, "o", color=BLUE, ms=5, label="Average")

    if mean_fit.get("ok"):
        Zf = cole(f_line, mean_fit["R0"], mean_fit["Rinf"], mean_fit["fc"], mean_fit["alpha"])
        a_mag.plot(f_line, np.abs(Zf), color=PINK, lw=2, label="Cole-Cole fit")
        a_ph.plot(f_line, np.degrees(np.angle(Zf)), color=PINK, lw=2, label="Cole-Cole fit")
        a_cole.plot(Zf.real, -Zf.imag, color=PINK, lw=2, label="Cole-Cole fit")
        zc = cole(mean_fit["fc"], mean_fit["R0"], mean_fit["Rinf"], mean_fit["fc"], mean_fit["alpha"])
        a_cole.plot(zc.real, -zc.imag, "s", color=PINK, ms=8, mfc="white", mew=2)

    if is_mock:
        Zm = mock_impedance(f_line)
        a_mag.plot(f_line, np.abs(Zm), "--", color=GRAY, label="Expected (mock load)")
        a_ph.plot(f_line, np.degrees(np.angle(Zm)), "--", color=GRAY, label="Expected (mock load)")
        a_cole.plot(Zm.real, -Zm.imag, "--", color=GRAY, label="Expected (mock load)")

    a_mag.set(title="Impedance magnitude", xlabel="Frequency (Hz)", ylabel="|Z| (Ω)")
    a_ph.set(title="Impedance phase", xlabel="Frequency (Hz)", ylabel="Phase (°)")
    a_cole.set(title="Cole-Cole plot (square = fc)", xlabel="R, real part (Ω)",
               ylabel="−X, −imaginary part (Ω)")
    a_cole.set_aspect("equal", adjustable="datalim")
    for a in (a_mag, a_ph, a_cole):
        a.grid(alpha=0.3, which="both")
        a.legend(fontsize=9)

    # Results panel: mean +/- SD and CV of the per-sweep fits
    a_txt.axis("off")
    lines = [f"Mean ± SD of {stats['n']} sweep fits (CV)"]
    for key, label, unit in PARAMS:
        st = stats[key]
        digits = 3 if key == "alpha" else 1
        lines.append(f"  {label:<4} {st['mean']:10.{digits}f} ± {st['sd']:.3g} {unit:<2} ({st['cv_pct']:.2f} %)")
    lines.append(f"  fit error {stats['rms_err_pct']['mean']:.2f} % on average")
    lines.append(f"  {len(freqs)} frequencies, {freqs.min():.0f} Hz to {freqs.max() / 1000:.0f} kHz")
    if is_mock:
        lines += ["", "Compared with the mock load's parts:"]
        for key, exp in mock_expected().items():
            label = dict((k, l) for k, l, _ in PARAMS)[key]
            got = stats[key]["mean"]
            lines.append(f"  {label:<4} expected {exp:8.1f}   error {(got - exp) / exp * 100:+.1f} %")
    a_txt.text(0.02, 0.98, "\n".join(lines), va="top", family="monospace", fontsize=10.5)
    a_txt.set_title("Fitted Cole-Cole parameters", loc="left")

    fig.tight_layout()
    return fig


# ---------------- Re-plotting saved data (no board needed) ----------------

def _sweep_files(tag, folder):
    """{frequency: path} for files named sweep_<tag>_<freq>Hz.csv (exact tag only)."""
    pattern = re.compile(rf"sweep_{re.escape(tag)}_(\d+)Hz\.csv$")
    files = {}
    for path in glob.glob(os.path.join(folder, f"sweep_{tag}_*Hz.csv")):
        match = pattern.search(os.path.basename(path))
        if match:
            files[int(match.group(1))] = path
    return files


def load_sweep(name, folder="."):
    """Load one sweep (sweep_<name>_<freq>Hz.csv files).

    Returns a list of (ch0, ch1, sample_rate), sorted by frequency.
    """
    files = _sweep_files(safe_name(name), folder)
    if not files:
        raise FileNotFoundError(f"No sweep_{safe_name(name)}_<freq>Hz.csv files in {os.path.abspath(folder)}")
    return [load_capture_csv(files[f]) for f in sorted(files)]


def load_repeats(name, folder="."):
    """Load every repeat of a run (sweep_<name>_r1_..., sweep_<name>_r2_..., ...).

    Returns (freqs, Z_runs), or None if this run has no repeat files.
    """
    tag = safe_name(name)
    runs = []
    k = 1
    while _sweep_files(f"{tag}_r{k}", folder):
        runs.append(_sweep_files(f"{tag}_r{k}", folder))
        k += 1
    if not runs:
        return None

    # Only keep frequencies every sweep has
    common = sorted(set.intersection(*(set(r) for r in runs)))
    freqs, Z_runs = None, []
    for files in runs:
        points = [impedance_from_capture(*load_capture_csv(files[f])) for f in common]
        Z_runs.append([p["z"] for p in points])
        if freqs is None:
            freqs = np.array([p["freq"] for p in points])
    return freqs, np.array(Z_runs)


def replot(name, folder=".", save=True):
    """Redo the dashboard for a run we already downloaded (averages repeats if there are any)."""
    repeats = load_repeats(name, folder)
    if repeats is not None:
        return show_repeats(name, *repeats, save=save, log=False)   # already logged on the board
    return show_sweep(load_sweep(name, folder), name=name, save=save)


def compare(names, folder=".", save=True):
    """Put several runs on the same plots, e.g. a healthy and a bruised banana.

    Runs with repeats are averaged first.
    """
    runs = []
    for name in names:
        repeats = load_repeats(name, folder)
        if repeats is not None:
            freqs, Z_runs = repeats
            Z = np.nanmean(Z_runs.real, axis=0) + 1j * np.nanmean(Z_runs.imag, axis=0)
        else:
            points = [impedance_from_capture(*c) for c in load_sweep(name, folder)]
            freqs = np.array([p["freq"] for p in points])
            Z = np.array([p["z"] for p in points])
        runs.append((name, freqs, Z, fit_cole(freqs, Z)))

    fig = _sweep_figure(runs, show_mock=any("mock" in n.lower() for n in names),
                        title="Comparison: " + " vs ".join(names))
    if save:
        _save_figure(fig, "_vs_".join(safe_name(n) for n in names), "compare")
    if IN_JUPYTER:
        plt.show()
    return runs


if __name__ == "__main__":
    # python pmod_dashboard.py <run name> [<another run name> ...]
    if len(sys.argv) == 2:
        replot(sys.argv[1])
    elif len(sys.argv) > 2:
        compare(sys.argv[1:])
    else:
        print(__doc__)
    if not IN_JUPYTER:
        plt.show()
