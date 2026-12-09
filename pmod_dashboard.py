import csv
import glob
import os
import re
import sys
from datetime import datetime

import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import least_squares


R_REF = 1000.0
R_SERIES = 10000.0
GAIN_I = 9.9
GAIN_V = 9.9

EXPECTED_VPP = 2.0
EXPECTED_CENTER_V = 1.65
EXPECTED_FREQ_HZ = 1000
ADC_LSB = 3.3 / 4096

MAX_CURRENT_UA_RMS = (EXPECTED_VPP / 2 / np.sqrt(2)) / (R_SERIES + R_REF) * 1e6

MOCK_RS = 100.0
MOCK_RP = 1000.0
MOCK_C = 100e-9

BLUE = "#2F5D8A"
PINK = "#D4537E"
GRAY = "#8A94A0"
RUN_COLORS = [BLUE, PINK, "#5A8FC2", "#E38AAA"]

IN_JUPYTER = "ipykernel" in sys.modules
LOG_FILE = "cole_results.csv"


def ask_name(prompt):
    while True:
        name = input(prompt).strip()
        if name != "":
            return name
        print("  Please type a name, e.g. mock_1 or banana_healthy_1")


def safe_name(name):
    name = re.sub(r"[^A-Za-z0-9_-]+", "_", name)
    name = name.strip("_")
    if name == "":
        name = "run"
    return name


def save_capture_csv(ch0, ch1, sample_rate, path):
    t = np.arange(len(ch0)) / sample_rate
    data = np.column_stack([t, ch0, ch1])
    np.savetxt(path, data, delimiter=",", header="time_s,ch0_v,ch1_v", comments="")


def load_capture_csv(path):
    f = open(path)
    first_line = f.readline()
    f.close()
    if first_line[0].isalpha():
        skip = 1
    else:
        skip = 0
    data = np.loadtxt(path, delimiter=",", skiprows=skip)
    t = data[:, 0]
    ch0 = data[:, 1]
    ch1 = data[:, 2]
    sample_rate = 1.0 / np.mean(np.diff(t))
    return ch0, ch1, sample_rate


def mock_impedance(freq_hz):
    w = 2 * np.pi * np.asarray(freq_hz, dtype=float)
    return MOCK_RS + MOCK_RP / (1 + 1j * w * MOCK_RP * MOCK_C)


def find_frequency(volts, sample_rate):
    x = (volts - volts.mean()) * np.hanning(len(volts))
    spectrum = np.abs(np.fft.rfft(x))
    freqs = np.fft.rfftfreq(len(volts), 1 / sample_rate)
    spectrum[freqs < 50] = 0

    k = int(np.argmax(spectrum))
    if k > 0 and k < len(spectrum) - 1:
        a = spectrum[k - 1]
        b = spectrum[k]
        c = spectrum[k + 1]
        k = k + 0.5 * (a - c) / (a - 2 * b + c)
    return k * sample_rate / len(volts)


def fit_sine(volts, sample_rate, freq):
    t = np.arange(len(volts)) / sample_rate
    ones = np.ones_like(t)
    sin_part = np.sin(2 * np.pi * freq * t)
    cos_part = np.cos(2 * np.pi * freq * t)
    A = np.column_stack([ones, t, sin_part, cos_part])
    coef = np.linalg.lstsq(A, volts, rcond=None)[0]
    I = coef[2]
    Q = coef[3]
    amp = np.hypot(I, Q)
    phase = np.degrees(np.arctan2(Q, I))
    noise = np.std(volts - A @ coef)
    return amp, phase, noise


def analyze_channel(volts, sample_rate, freq):
    amp, phase, noise = fit_sine(volts, sample_rate, freq)
    result = {}
    result["center"] = volts.mean()
    result["vpp"] = 2 * amp
    result["amp"] = amp
    result["phase"] = phase
    result["noise_rms"] = noise
    result["codes_used"] = int(round((volts.max() - volts.min()) / ADC_LSB)) + 1
    result["clipping"] = volts.max() > 3.25 or volts.min() < 0.05
    return result


def impedance_from_capture(ch0, ch1, sample_rate):
    freq = find_frequency(ch1, sample_rate)
    c0 = analyze_channel(ch0, sample_rate, freq)
    c1 = analyze_channel(ch1, sample_rate, freq)

    v_r7 = c0["amp"] / GAIN_I
    v_sample = c1["amp"] / GAIN_V
    i_peak = v_r7 / R_REF

    if i_peak > 0:
        mag = v_sample / i_peak
    else:
        mag = float("nan")
    phase = (c1["phase"] - c0["phase"] + 180) % 360 - 180

    result = {}
    result["freq"] = freq
    result["mag"] = mag
    result["phase"] = phase
    result["z"] = mag * np.exp(1j * np.radians(phase))
    result["i_rms_ua"] = i_peak / np.sqrt(2) * 1e6
    result["ch0"] = c0
    result["ch1"] = c1
    return result


def cole(f, R0, Rinf, fc, alpha):
    return Rinf + (R0 - Rinf) / (1 + (1j * f / fc) ** alpha)


def fit_cole(freqs, Z):
    freqs = np.asarray(freqs, dtype=float)
    Z = np.asarray(Z, dtype=complex)
    if len(freqs) < 5:
        return {"ok": False, "reason": "needs at least 5 frequencies"}

    weights = 1 / np.abs(Z)

    def residuals(p):
        Rinf = p[0]
        dR = p[1]
        logfc = p[2]
        alpha = p[3]
        model = cole(freqs, Rinf + dR, Rinf, 10 ** logfc, alpha)
        err = (model - Z) * weights
        return np.concatenate([err.real, err.imag])

    Rinf_guess = max(Z.real[np.argmax(freqs)] * 0.8, 1.0)
    R0_guess = max(Z.real[np.argmin(freqs)] * 1.2, Rinf_guess * 1.5)
    fc_guess = freqs[np.argmax(-Z.imag)]
    start = [Rinf_guess, R0_guess - Rinf_guess, np.log10(fc_guess), 0.8]
    lower = [0, 0, np.log10(freqs.min() / 100), 0.3]
    upper = [np.inf, np.inf, np.log10(freqs.max() * 100), 1.0]

    r = least_squares(residuals, start, bounds=(lower, upper))
    Rinf = r.x[0]
    dR = r.x[1]
    logfc = r.x[2]
    alpha = r.x[3]
    R0 = Rinf + dR
    fc = 10 ** logfc

    dof = max(len(r.fun) - 4, 1)
    try:
        cov = np.linalg.inv(r.jac.T @ r.jac) * (r.fun @ r.fun) / dof
        sd = np.sqrt(np.diag(cov))
        sd_R0 = np.sqrt(cov[0, 0] + cov[1, 1] + 2 * cov[0, 1])
        sd_fc = fc * np.log(10) * sd[2]
    except np.linalg.LinAlgError:
        sd = [np.nan, np.nan, np.nan, np.nan]
        sd_R0 = np.nan
        sd_fc = np.nan

    Zfit = cole(freqs, R0, Rinf, fc, alpha)
    rms_err_pct = np.sqrt(np.mean(np.abs(Zfit - Z) ** 2 / np.abs(Z) ** 2)) * 100

    result = {}
    result["ok"] = True
    result["R0"] = R0
    result["Rinf"] = Rinf
    result["fc"] = fc
    result["alpha"] = alpha
    result["tau"] = 1 / (2 * np.pi * fc)
    result["rms_err_pct"] = rms_err_pct
    result["sd"] = {"R0": sd_R0, "Rinf": sd[0], "fc": sd_fc, "alpha": sd[3]}
    return result


def check(label, ok):
    if ok:
        return "PASS  " + label
    return "FAIL  " + label


def show_dashboard(ch0=None, ch1=None, sample_rate=None, name="", csv_path=None, save=True):
    if ch0 is None:
        ch0, ch1, sample_rate = load_capture_csv(csv_path)

    z = impedance_from_capture(ch0, ch1, sample_rate)
    c0 = z["ch0"]
    c1 = z["ch1"]

    print("=" * 64)
    print(f"DASHBOARD FOR {name.upper()}")
    print(f"Sample rate {sample_rate / 1000:.1f} kS/s   {len(ch0)} samples   "
          f"{len(ch0) / sample_rate * 1000:.2f} ms")
    print("=" * 64)
    for label, c in [("ch0 (current)", c0), ("ch1 (voltage)", c1)]:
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
    freq_ok = abs(z["freq"] - EXPECTED_FREQ_HZ) < 0.02 * EXPECTED_FREQ_HZ
    print(check(f"frequency within 2% of {EXPECTED_FREQ_HZ} Hz", freq_ok))
    for label, c in [("ch0", c0), ("ch1", c1)]:
        print(check(f"{label} big enough to measure (20+ ADC codes)", c["codes_used"] >= 20))
        print(check(f"{label} not clipping", not c["clipping"]))
        print(check(f"{label} centered near {EXPECTED_CENTER_V} V",
                    abs(c["center"] - EXPECTED_CENTER_V) < 0.15))
    print(check(f"current below {MAX_CURRENT_UA_RMS:.0f} uA rms",
                z["i_rms_ua"] < MAX_CURRENT_UA_RMS))

    t_ms = np.arange(len(ch0)) / sample_rate * 1000
    end_ms = min(3 * 1000 / max(z["freq"], 1), t_ms[-1])
    show = t_ms <= end_ms

    fig, ax = plt.subplots(1, 3, figsize=(15, 4.5))
    fig.suptitle(f"{name}: {z['freq']:.0f} Hz, |Z| = {z['mag']:.0f} Ω, "
                 f"phase {z['phase']:+.1f}°", fontsize=13)

    a = ax[0]
    a.plot(t_ms[show], ch0[show], color=BLUE, label="ch0: current")
    a.plot(t_ms[show], ch1[show], color=PINK, label="ch1: voltage")
    a.set(title="Raw waveforms", xlabel="Time (ms)", ylabel="Volts")
    a.legend()
    a.grid(alpha=0.3)

    a = ax[1]
    ch0_norm = (ch0[show] - c0["center"]) / max(c0["amp"], 1e-12)
    ch1_norm = (ch1[show] - c1["center"]) / max(c1["amp"], 1e-12)
    a.plot(t_ms[show], ch0_norm, color=BLUE, label="ch0")
    a.plot(t_ms[show], ch1_norm, color=PINK, label="ch1")
    a.set(title=f"Same size, to compare phase (shift {z['phase']:+.1f}°)",
          xlabel="Time (ms)", ylabel="Normalized")
    a.legend()
    a.grid(alpha=0.3)

    a = ax[2]
    for volts, color, label in [(ch0, BLUE, "ch0"), (ch1, PINK, "ch1")]:
        spec = np.abs(np.fft.rfft((volts - volts.mean()) * np.hanning(len(volts))))
        f_axis = np.fft.rfftfreq(len(volts), 1 / sample_rate)
        a.semilogy(f_axis / 1000, spec + 1e-9, color=color, label=label)
    a.set(title="Spectrum", xlabel="Frequency (kHz)", ylabel="Magnitude",
          xlim=(0, min(sample_rate / 2000, 10 * z["freq"] / 1000)))
    a.legend()
    a.grid(alpha=0.3)

    fig.tight_layout()
    if save:
        _save_figure(fig, name, "single")
    return z


def calibration_factors(freqs, cal_captures, r_cal):
    cal_f = []
    cal_z = []
    for c in cal_captures:
        result = impedance_from_capture(*c)
        cal_f.append(result["freq"])
        cal_z.append(result["z"])
    cal_f = np.array(cal_f)
    cal_z = np.array(cal_z)

    idx = []
    for f in freqs:
        idx.append(int(np.argmin(np.abs(cal_f - f))))
    return r_cal / cal_z[idx]


def show_sweep(captures, cal_captures=None, r_cal=None, name="", save=True):
    points = []
    for c in captures:
        points.append(impedance_from_capture(*c))
    points.sort(key=lambda p: p["freq"])

    freqs = np.array([p["freq"] for p in points])
    Z = np.array([p["z"] for p in points])
    currents = np.array([p["i_rms_ua"] for p in points])
    sample_rate = captures[0][2]

    flags = []
    for p in points:
        problems = []
        if p["ch0"]["clipping"] or p["ch1"]["clipping"]:
            problems.append("clipping")
        if min(p["ch0"]["codes_used"], p["ch1"]["codes_used"]) < 20:
            problems.append("small signal")
        if sample_rate / p["freq"] < 5:
            problems.append("few samples/cycle")
        flags.append(", ".join(problems))

    calibrated = False
    if cal_captures and r_cal:
        calibrated = True
        Z = Z * calibration_factors(freqs, cal_captures, r_cal)

    fit = fit_cole(freqs, Z)
    is_mock = "mock" in name.lower()

    print("=" * 64)
    print(f"DASHBOARD FOR {name.upper()}")
    if calibrated:
        print(f"Impedance spectrum ({len(freqs)} frequencies, calibrated)")
    else:
        print(f"Impedance spectrum ({len(freqs)} frequencies)")
    print("=" * 64)
    print(f"{'freq Hz':>10} {'|Z| ohm':>10} {'phase':>8} {'R ohm':>10} {'X ohm':>10} {'I uA rms':>9}  flags")
    for i in range(len(freqs)):
        z = Z[i]
        print(f"{freqs[i]:10.1f} {abs(z):10.1f} {np.degrees(np.angle(z)):8.1f} "
              f"{z.real:10.1f} {z.imag:10.1f} {currents[i]:9.1f}  {flags[i]}")

    any_clipping = False
    for flag in flags:
        if "clipping" in flag:
            any_clipping = True
    if any_clipping:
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
            print("  vs mock load (expected from the parts):")
            expected = mock_expected()
            for key in expected:
                exp = expected[key]
                error = (fit[key] - exp) / exp * 100
                print(f"    {key:<5} expected {exp:9.1f}   got {fit[key]:9.1f}   ({error:+.1f} %)")
        log_fit(name, fit, len(freqs))
    else:
        print(f"Cole-Cole fit skipped: {fit['reason']}")
    print("-" * 64)

    fig = _sweep_figure([(name, freqs, Z, fit)], show_mock=is_mock,
                        title=f"{name}: impedance spectrum and Cole-Cole fit")
    if save:
        _save_figure(fig, name, "sweep")
    if IN_JUPYTER:
        plt.show()

    return {"freqs": freqs, "Z": Z, "cole": fit, "calibrated": calibrated}


def _sweep_figure(runs, show_mock=False, title=""):
    fig, ax = plt.subplots(2, 2, figsize=(13, 9.5))
    fig.suptitle(title, fontsize=14)
    a_mag = ax[0, 0]
    a_ph = ax[0, 1]
    a_cole = ax[1, 0]
    a_txt = ax[1, 1]

    all_freqs = np.concatenate([run[1] for run in runs])
    f_line = np.logspace(np.log10(all_freqs.min() / 2), np.log10(all_freqs.max() * 2), 300)
    single = len(runs) == 1

    for k in range(len(runs)):
        name, freqs, Z, fit = runs[k]
        if single:
            c_meas = BLUE
            c_fit = PINK
            label = "Measured"
        else:
            c_meas = RUN_COLORS[k % len(RUN_COLORS)]
            c_fit = c_meas
            label = name

        a_mag.loglog(freqs, np.abs(Z), "o", color=c_meas, ms=5, label=label)
        a_ph.semilogx(freqs, np.degrees(np.angle(Z)), "o", color=c_meas, ms=5, label=label)
        a_cole.plot(Z.real, -Z.imag, "o", color=c_meas, ms=5, label=label)

        if fit["ok"]:
            Zf = cole(f_line, fit["R0"], fit["Rinf"], fit["fc"], fit["alpha"])
            if single:
                fit_label = "Cole-Cole fit"
            else:
                fit_label = None
            a_mag.loglog(f_line, np.abs(Zf), color=c_fit, lw=2, label=fit_label)
            a_ph.semilogx(f_line, np.degrees(np.angle(Zf)), color=c_fit, lw=2, label=fit_label)
            a_cole.plot(Zf.real, -Zf.imag, color=c_fit, lw=2, label=fit_label)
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
    for a in [a_mag, a_ph, a_cole]:
        a.grid(alpha=0.3, which="both")
        a.legend(fontsize=9)

    a_txt.axis("off")
    lines = []
    for name, freqs, Z, fit in runs:
        lines.append(name)
        if fit["ok"]:
            sd = fit["sd"]
            lines.append(f"  R0     {fit['R0']:10.1f} Ω   ± {sd['R0']:.3g}")
            lines.append(f"  R∞     {fit['Rinf']:10.1f} Ω   ± {sd['Rinf']:.3g}")
            lines.append(f"  fc     {fit['fc']:10.1f} Hz  ± {sd['fc']:.3g}")
            lines.append(f"  α      {fit['alpha']:10.3f}     ± {sd['alpha']:.2g}")
            lines.append(f"  fit error  {fit['rms_err_pct']:.2f} %")
        else:
            lines.append("  Cole-Cole fit skipped")
        lines.append(f"  {len(freqs)} frequencies, {freqs.min():.0f} Hz to {freqs.max() / 1000:.0f} kHz")
        lines.append("")

    if len(runs) == 2 and runs[0][3]["ok"] and runs[1][3]["ok"]:
        first = runs[0][3]
        second = runs[1][3]
        lines.append(f"Change from {runs[0][0]} to {runs[1][0]}:")
        for key, label in [("R0", "R0"), ("Rinf", "R∞"), ("fc", "fc"), ("alpha", "α")]:
            change = (second[key] - first[key]) / first[key] * 100
            lines.append(f"  {label:<6} {change:+.1f} %")

    a_txt.text(0.02, 0.98, "\n".join(lines), va="top", family="monospace", fontsize=10.5)
    a_txt.set_title("Fitted Cole-Cole parameters", loc="left")

    fig.tight_layout()
    return fig


def _save_figure(fig, name, kind):
    time_text = datetime.now().strftime("%Y%m%d_%H%M%S")
    path = f"dashboard_{safe_name(name)}_{kind}_{time_text}.png"
    fig.savefig(path, dpi=150)
    print(f"Saved picture: {os.path.abspath(path)}")


def log_fit(name, fit, n_freqs, quiet=False):
    new_file = not os.path.exists(LOG_FILE)
    f = open(LOG_FILE, "a", newline="")
    writer = csv.writer(f)
    if new_file:
        writer.writerow(["time", "name", "R0_ohm", "Rinf_ohm", "fc_hz", "alpha",
                         "fit_error_pct", "n_freqs"])
    time_text = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    writer.writerow([time_text, name, f"{fit['R0']:.2f}", f"{fit['Rinf']:.2f}",
                     f"{fit['fc']:.2f}", f"{fit['alpha']:.4f}", f"{fit['rms_err_pct']:.3f}", n_freqs])
    f.close()
    if not quiet:
        print(f"Added to log: {os.path.abspath(LOG_FILE)}")


PARAMS = [("R0", "R0", "Ω"), ("Rinf", "R∞", "Ω"), ("fc", "fc", "Hz"), ("alpha", "α", "")]


def mock_expected():
    return {"R0": MOCK_RS + MOCK_RP, "Rinf": MOCK_RS,
            "fc": 1 / (2 * np.pi * MOCK_RP * MOCK_C), "alpha": 1.0}


def fit_stats(fits):
    good = []
    for f in fits:
        if f.get("ok"):
            good.append(f)

    stats = {}
    for key in ["R0", "Rinf", "fc", "tau", "alpha", "rms_err_pct"]:
        vals = np.array([f[key] for f in good])
        if len(vals) > 0:
            mean = vals.mean()
        else:
            mean = np.nan
        if len(vals) > 1:
            sd = vals.std(ddof=1)
        else:
            sd = np.nan
        if mean:
            cv = sd / mean * 100
        else:
            cv = np.nan
        stats[key] = {"mean": mean, "sd": sd, "cv_pct": cv}
    stats["n"] = len(good)
    return stats


def show_repeats(name, freqs, Z_runs, save=True, log=True):
    freqs = np.asarray(freqs, dtype=float)
    Z_runs = np.atleast_2d(np.asarray(Z_runs, dtype=complex))
    n_runs = len(Z_runs)

    Z_mean = np.nanmean(Z_runs.real, axis=0) + 1j * np.nanmean(Z_runs.imag, axis=0)
    mag = np.abs(Z_runs)
    phase = np.degrees(np.angle(Z_runs))
    if n_runs > 1:
        mag_sd = np.nanstd(mag, axis=0, ddof=1)
        phase_sd = np.nanstd(phase, axis=0, ddof=1)
    else:
        mag_sd = np.full(len(freqs), np.nan)
        phase_sd = np.full(len(freqs), np.nan)

    fits = []
    for z in Z_runs:
        good = ~np.isnan(z)
        fits.append(fit_cole(freqs[good], z[good]))
    stats = fit_stats(fits)
    mean_fit = fit_cole(freqs, Z_mean)
    is_mock = "mock" in name.lower()

    print("=" * 72)
    print(f"DASHBOARD FOR {name.upper()}: {n_runs} sweeps, {len(freqs)} frequencies")
    print("=" * 72)
    print(f"{'freq Hz':>10} {'|Z| mean':>10} {'|Z| sd':>9} {'CV %':>6} {'phase':>8} {'sd':>5}")
    for i in range(len(freqs)):
        cv = mag_sd[i] / np.abs(Z_mean[i]) * 100
        print(f"{freqs[i]:10.1f} {np.abs(Z_mean[i]):10.1f} {mag_sd[i]:9.1f} {cv:6.2f} "
              f"{np.degrees(np.angle(Z_mean[i])):8.1f} {phase_sd[i]:5.2f}")
    print("-" * 72)
    print("Cole-Cole fit of each sweep")
    print(f"{'sweep':>7} {'R0 ohm':>10} {'Rinf ohm':>10} {'fc Hz':>9} {'alpha':>7} {'err %':>6}")
    for k in range(len(fits)):
        fit = fits[k]
        if fit.get("ok"):
            print(f"{k + 1:>7} {fit['R0']:10.1f} {fit['Rinf']:10.1f} {fit['fc']:9.1f} "
                  f"{fit['alpha']:7.3f} {fit['rms_err_pct']:6.2f}")
        else:
            print(f"{k + 1:>7}   fit failed")

    print(f"{'mean':>7} {stats['R0']['mean']:10.1f} {stats['Rinf']['mean']:10.1f} "
          f"{stats['fc']['mean']:9.1f} {stats['alpha']['mean']:7.3f} {stats['rms_err_pct']['mean']:6.2f}")
    print(f"{'sd':>7} {stats['R0']['sd']:10.1f} {stats['Rinf']['sd']:10.1f} "
          f"{stats['fc']['sd']:9.1f} {stats['alpha']['sd']:7.3f} {stats['rms_err_pct']['sd']:6.2f}")
    print(f"{'CV %':>7} {stats['R0']['cv_pct']:10.2f} {stats['Rinf']['cv_pct']:10.2f} "
          f"{stats['fc']['cv_pct']:9.2f} {stats['alpha']['cv_pct']:7.2f}")

    if is_mock:
        print("  vs mock load (expected from the parts):")
        expected = mock_expected()
        for key in expected:
            exp = expected[key]
            got = stats[key]["mean"]
            error = (got - exp) / exp * 100
            print(f"    {key:<5} expected {exp:9.1f}   mean {got:9.1f}   ({error:+.1f} %)")
    print("-" * 72)

    if log:
        for k in range(len(fits)):
            if fits[k].get("ok"):
                log_fit(f"{name}_r{k + 1}", fits[k], len(freqs), quiet=True)
        print(f"Added {stats['n']} fits to the log: {os.path.abspath(LOG_FILE)}")

    fig = _repeat_figure(name, freqs, Z_runs, Z_mean, mag_sd, phase_sd, mean_fit, stats, is_mock)
    if save:
        _save_figure(fig, name, "average")
    if IN_JUPYTER:
        plt.show()

    return {"freqs": freqs, "Z_runs": Z_runs, "Z_mean": Z_mean, "mag_sd": mag_sd,
            "phase_sd": phase_sd, "fits": fits, "stats": stats, "mean_fit": mean_fit}


def _repeat_figure(name, freqs, Z_runs, Z_mean, mag_sd, phase_sd, mean_fit, stats, is_mock):
    fig, ax = plt.subplots(2, 2, figsize=(13, 9.5))
    fig.suptitle(f"{name}: average of {len(Z_runs)} sweeps", fontsize=14)
    a_mag = ax[0, 0]
    a_ph = ax[0, 1]
    a_cole = ax[1, 0]
    a_txt = ax[1, 1]
    f_line = np.logspace(np.log10(freqs.min() / 2), np.log10(freqs.max() * 2), 300)

    for k in range(len(Z_runs)):
        Z = Z_runs[k]
        if k == 0:
            label = "Each sweep"
        else:
            label = None
        a_mag.loglog(freqs, np.abs(Z), ".", color=BLUE, alpha=0.3, label=label)
        a_ph.semilogx(freqs, np.degrees(np.angle(Z)), ".", color=BLUE, alpha=0.3, label=label)
        a_cole.plot(Z.real, -Z.imag, ".", color=BLUE, alpha=0.3, label=label)

    a_mag.errorbar(freqs, np.abs(Z_mean), yerr=mag_sd, fmt="o", color=BLUE, ms=5, capsize=3,
                   label="Average ± SD")
    a_ph.errorbar(freqs, np.degrees(np.angle(Z_mean)), yerr=phase_sd, fmt="o", color=BLUE, ms=5,
                  capsize=3, label="Average ± SD")
    a_mag.set_xscale("log")
    a_mag.set_yscale("log")
    a_ph.set_xscale("log")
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
    for a in [a_mag, a_ph, a_cole]:
        a.grid(alpha=0.3, which="both")
        a.legend(fontsize=9)

    a_txt.axis("off")
    lines = [f"Mean ± SD of {stats['n']} sweep fits (CV)"]
    for key, label, unit in PARAMS:
        st = stats[key]
        if key == "alpha":
            mean_text = f"{st['mean']:10.3f}"
        else:
            mean_text = f"{st['mean']:10.1f}"
        lines.append(f"  {label:<4} {mean_text} ± {st['sd']:.3g} {unit:<2} ({st['cv_pct']:.2f} %)")
    lines.append(f"  fit error {stats['rms_err_pct']['mean']:.2f} % on average")
    lines.append(f"  {len(freqs)} frequencies, {freqs.min():.0f} Hz to {freqs.max() / 1000:.0f} kHz")

    if is_mock:
        lines.append("")
        lines.append("Compared with the mock load's parts:")
        labels = {"R0": "R0", "Rinf": "R∞", "fc": "fc", "alpha": "α"}
        expected = mock_expected()
        for key in expected:
            exp = expected[key]
            got = stats[key]["mean"]
            error = (got - exp) / exp * 100
            lines.append(f"  {labels[key]:<4} expected {exp:8.1f}   error {error:+.1f} %")

    a_txt.text(0.02, 0.98, "\n".join(lines), va="top", family="monospace", fontsize=10.5)
    a_txt.set_title("Fitted Cole-Cole parameters", loc="left")

    fig.tight_layout()
    return fig


def _sweep_files(tag, folder):
    pattern = re.compile(rf"sweep_{re.escape(tag)}_(\d+)Hz\.csv$")
    files = {}
    for path in glob.glob(os.path.join(folder, f"sweep_{tag}_*Hz.csv")):
        match = pattern.search(os.path.basename(path))
        if match:
            files[int(match.group(1))] = path
    return files


def load_sweep(name, folder="."):
    tag = safe_name(name)
    files = _sweep_files(tag, folder)
    if not files:
        raise FileNotFoundError(f"No sweep_{tag}_<freq>Hz.csv files in {os.path.abspath(folder)}")
    captures = []
    for freq in sorted(files):
        captures.append(load_capture_csv(files[freq]))
    return captures


def load_repeats(name, folder="."):
    tag = safe_name(name)
    runs = []
    k = 1
    while _sweep_files(f"{tag}_r{k}", folder):
        runs.append(_sweep_files(f"{tag}_r{k}", folder))
        k += 1
    if not runs:
        return None

    common = set(runs[0])
    for files in runs[1:]:
        common = common & set(files)
    common = sorted(common)

    freqs = None
    Z_runs = []
    for files in runs:
        Z = []
        freq_list = []
        for f in common:
            point = impedance_from_capture(*load_capture_csv(files[f]))
            Z.append(point["z"])
            freq_list.append(point["freq"])
        Z_runs.append(Z)
        if freqs is None:
            freqs = np.array(freq_list)
    return freqs, np.array(Z_runs)


def replot(name, folder=".", save=True):
    repeats = load_repeats(name, folder)
    if repeats is not None:
        freqs, Z_runs = repeats
        return show_repeats(name, freqs, Z_runs, save=save, log=False)
    return show_sweep(load_sweep(name, folder), name=name, save=save)


def compare(names, folder=".", save=True):
    runs = []
    for name in names:
        repeats = load_repeats(name, folder)
        if repeats is not None:
            freqs, Z_runs = repeats
            Z = np.nanmean(Z_runs.real, axis=0) + 1j * np.nanmean(Z_runs.imag, axis=0)
        else:
            freqs = []
            Z = []
            for c in load_sweep(name, folder):
                point = impedance_from_capture(*c)
                freqs.append(point["freq"])
                Z.append(point["z"])
            freqs = np.array(freqs)
            Z = np.array(Z)
        runs.append((name, freqs, Z, fit_cole(freqs, Z)))

    has_mock = False
    for n in names:
        if "mock" in n.lower():
            has_mock = True

    fig = _sweep_figure(runs, show_mock=has_mock, title="Comparison: " + " vs ".join(names))
    if save:
        tags = []
        for n in names:
            tags.append(safe_name(n))
        _save_figure(fig, "_vs_".join(tags), "compare")
    if IN_JUPYTER:
        plt.show()
    return runs


if __name__ == "__main__":
    if len(sys.argv) == 2:
        replot(sys.argv[1])
    elif len(sys.argv) > 2:
        compare(sys.argv[1:])
    else:
        print("Usage:")
        print("    python pmod_dashboard.py mock                            re-plot one run")
        print("    python pmod_dashboard.py banana_healthy banana_bruised   compare runs")
    if not IN_JUPYTER:
        plt.show()
