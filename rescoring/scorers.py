"""The three scorers behind one function. All use package defaults, none is tuned.

score(eeg, eog, emg, fs) takes microvolt arrays (eog and emg may be None) and returns
{"yasa": codes, "usleep": codes, "gssc": codes}, one code per 30 s epoch:
0 wake, 1 N1, 2 N2, 3 N3, 4 REM, -1 not scored.
"""
import contextlib
import io
import warnings

import numpy as np

warnings.filterwarnings("ignore")
EPOCH = 30
_gssc = None


def _raw(eeg, eog, emg, fs):
    import mne
    mne.set_log_level("ERROR")
    data, names, types = [eeg], ["C4-M1"], ["eeg"]
    if eog is not None:
        data.append(eog); names.append("EOG"); types.append("eog")
    if emg is not None:
        data.append(emg); names.append("EMG"); types.append("emg")
    return mne.io.RawArray(np.vstack(data) * 1e-6, mne.create_info(names, float(fs), types))


def yasa(eeg, eog, emg, fs):
    import yasa as y
    st = y.SleepStaging(_raw(eeg, eog, emg, fs), eeg_name="C4-M1", eog_name=None if eog is None else "EOG",
                        emg_name=None if emg is None else "EMG").predict()
    st = getattr(st, "hypno", st)
    code = {"W": 0, "WAKE": 0, "N1": 1, "N2": 2, "N3": 3, "R": 4, "REM": 4}
    return np.array([code[str(s).upper()] for s in st])


WEIGHTS = {"u-sleep-nsrr-2024.onnx": "0e9241267fada6e308f83dd96c4cebd80412028e4bb5ff67cfe7272b77c9d7bb",
           "u-sleep-nsrr-2024_eeg.onnx": "5574226e85f626b62d11823871e30d15e33569a08cccd4ee10341fbb79f92141"}
_checked = False


def weights():
    """NIDRA only fetches its models from its own window, so fetch this exact version here and check it."""
    global _checked
    if _checked:
        return
    import hashlib
    from pathlib import Path
    from NIDRA import utils
    for name, sha in WEIGHTS.items():
        p = Path(utils.get_model_path(name))
        if not p.exists():
            from huggingface_hub import hf_hub_download
            hf_hub_download("pzerr/NIDRA_models", name, revision="f6599b13b8a3a68f4e19aa99bfbfbca262493d88", local_dir=p.parent)
        if hashlib.sha256(p.read_bytes()).hexdigest() != sha:
            raise ValueError(f"{p} is not the model version used here")
    _checked = True


def usleep(eeg, eog, emg, fs):
    weights()
    import onnxruntime
    from NIDRA.psg_scorer import PSGScorer
    onnxruntime.set_default_logger_severity(3)
    if fs != int(fs):
        raise ValueError("U-Sleep needs a whole-number sampling rate")
    x, names = [eeg], ["C4-M1"]
    if eog is not None:
        x.append(eog); names.append("EOG")
    st, _ = PSGScorer(input=np.vstack(x) * 1e-6, sfreq=int(fs), channels=names, hypnogram=False).score()
    st = np.asarray(st).astype(int)
    return np.where(st == 5, 4, np.where((st >= 0) & (st <= 3), st, -1))      # NIDRA codes REM as 5


def gssc(eeg, eog, emg, fs):
    global _gssc
    import torch
    from importlib.resources import files
    from gssc.infer import EEGInfer
    if _gssc is None:
        nets = [torch.load(files("gssc.nets").joinpath(n), weights_only=False, map_location="cpu")
                for n in ("sig_net_v1.pt", "gru_net_v1.pt")]
        _gssc = EEGInfer(net=nets[0], con_net=nets[1], use_cuda=False)
    pad = lambda a: None if a is None else np.pad(a, (0, 2), mode="edge")       # else GSSC drops the last epoch
    # eog_drop also adds the EEG-only combination, eeg_drop the EOG-only one: the package default
    out, _ = _gssc.mne_infer(_raw(pad(eeg), pad(eog), None, fs), eeg=["C4-M1"],
                             eog=[] if eog is None else ["EOG"], eeg_drop=eog is not None, eog_drop=True)
    return np.asarray(out).astype(int)


SCORERS = {"yasa": yasa, "usleep": usleep, "gssc": gssc}


def score(eeg, eog, emg, fs, which=SCORERS):
    n = int(len(eeg) // (EPOCH * fs))
    cut = int(n * EPOCH * fs)
    x = [None if a is None else np.asarray(a, float)[:cut] for a in (eeg, eog, emg)]
    out = {}
    for k in which:
        with contextlib.redirect_stdout(io.StringIO()):
            st = SCORERS[k](*x, fs)
        if abs(len(st) - n) > 1:
            raise RuntimeError(f"{k} returned {len(st)} epochs for {n}")
        out[k] = np.r_[st, np.full(max(0, n - len(st)), -1)][:n].astype(np.int8)
    return out
