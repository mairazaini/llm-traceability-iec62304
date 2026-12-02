"""
ablation/adversarial_renaming.py
─────────────────────────────────────────────────────────────────────────────
Adversarial ablation: rename domain-specific identifiers to stress-test
whether the LLM is REASONING about test semantics or PATTERN-MATCHING
against training-set memory.

THE CORE CONCERN
----------------
GPT-4o was trained on a corpus that almost certainly contains:
    - The text of IEC 62304 and adjacent regulatory standards
    - Open-source medical device control code from GitHub
    - StackOverflow questions about dental imaging software
    - DICOM library documentation

If GPT-4o achieves high F1 on the v1 dataset, we cannot distinguish
between two hypotheses:
    H_reasoning: the model is reading the test source and reasoning
                 about its behaviour vs the requirement.
    H_memory:    the model recognises identifier patterns (e.g.,
                 "DoseLimitExceededError" + "2.1 mGy") from training
                 data and short-circuits to a memorised answer.

If H_memory dominates, the system will silently fail on novel codebases
that use different terminology — exactly the deployment scenario the
project claims to enable.

THE STRESS TEST
---------------
We rename every domain-specific identifier in both the requirements
text and the test source code to semantically empty placeholders:

    Requirements:
        "dose limit"        → "threshold-A"
        "X-ray emission"    → "process-X"
        "interlock"         → "gate-G"
        "DICOM"             → "protocol-P"
        "exposure"          → "operation-O"
        "tube voltage"      → "parameter-V"
        ...

    Test source:
        SensorTimeoutError  → ErrorType_T1
        DoseLimitExceeded   → ErrorType_T2
        XrayController      → ControllerClass
        initiate_exposure   → execute_operation
        ...

A consistent rename map is applied to BOTH the requirement and the matching
test, so a human reader could still solve the task. If the LLM cannot —
i.e., if F1 drops sharply on the renamed dataset — that is evidence of
training-set memorisation.

INTERPRETATION OF RESULTS
-------------------------
| F1 drop on renamed | Interpretation                                          |
|--------------------|---------------------------------------------------------|
| < 0.05             | Strong reasoning; minimal memorisation effect           |
| 0.05 – 0.15        | Mixed; the model uses both reasoning and surface cues   |
| > 0.15             | Heavy reliance on memorised patterns; deployment risk   |

This number MUST be reported. A reviewer asking "did you test for
contamination?" needs a defensible answer.
"""

from __future__ import annotations
import csv
import re
from pathlib import Path
from copy import deepcopy

from seed_everything import GLOBAL_SEED


# ── rename maps ───────────────────────────────────────────────────────────
# These are deliberately consistent: the same source token always maps to
# the same renamed token. The map covers identifiers that appear in BOTH
# the requirements text and the test source, plus any test-source-only
# identifiers that carry domain semantics.

REQUIREMENT_RENAMES = {
    # Domain nouns
    r"\bX-ray emission\b":      "process-X",
    r"\bX-ray exposure\b":      "operation-O",
    r"\bexposure command\b":    "command-Q",
    r"\bexposure event\b":      "operation-event",
    r"\bexposure parameters\b": "parameters-set",
    r"\bexposure controls\b":   "operation-controls",
    r"\bexposure sequence\b":   "operation-sequence",
    r"\bexposure button\b":     "trigger-button",
    r"\bexposure\b":            "operation",
    r"\bdose\b":                "magnitude",
    r"\btube voltage\b":        "parameter-V",
    r"\btube temperature\b":    "sensor-Tt",
    r"\bdetector temperature\b":"sensor-Td",
    r"\bsensor acknowledgement\b":"signal-ack",
    r"\bsensor\b":              "transducer",
    r"\binterlock signal\b":    "gate-G signal",
    r"\binterlock\b":           "gate-G",
    r"\bcollimator\b":          "aperture-C",
    r"\bDICOM\b":               "protocol-P",
    r"\bDICOM node\b":          "protocol-P node",
    r"\bDICOM server\b":        "protocol-P server",
    r"\bimage acquisition\b":   "data-capture",
    r"\bclinical profile\b":    "preset-K",
    r"\bIEC 62304\b":           "standard-S",
    r"\boperator authentication\b":"agent-authn",
    r"\boperator_id\b":         "agent-id",
    r"\baudit file\b":          "ledger-file",
    r"\baudit log entry\b":     "ledger entry",
    # Domain units
    r"\bmGy\b":                 "units-U1",
    r"\bkV\b":                  "units-U2",
    r"\bms\b":                  "units-U3",
    r"\bdegrees Celsius\b":     "units-U4",
}

TEST_SOURCE_RENAMES = {
    # Exception classes — these are the strongest memorisation cues
    "SensorTimeoutError":         "ErrorType_T1",
    "DoseLimitExceededError":     "ErrorType_T2",
    "InterlockNotClearError":     "ErrorType_T3",
    "AcquisitionTimeoutError":    "ErrorType_T4",
    "XrayTubeOverheatError":      "ErrorType_T5",
    "CollimatorOutOfRangeError":  "ErrorType_T6",
    "AuthenticationError":        "ErrorType_T7",
    "InvalidClinicalProfileError":"ErrorType_T8",
    "ImageDimensionError":        "ErrorType_T9",
    # Controller class & methods
    "XrayController":             "ControllerClass",
    "initiate_exposure":          "execute_operation",
    "complete_acquisition":       "finish_capture",
    "validate_image":             "validate_payload",
    "check_tube_temperature":     "check_sensor_Tt",
    "check_detector_temperature": "check_sensor_Td",
    "check_interlock":            "check_gate_G",
    "check_collimator":           "check_aperture_C",
    "validate_voltage":           "validate_param_V",
    "validate_dose":              "validate_magnitude",
    "set_dicom_status":           "set_protocol_status",
    "get_dicom_status":           "get_protocol_status",
    "handle_network_loss":        "handle_link_loss",
    "reset_session":              "reset_context",
    "get_session_summary":        "get_context_summary",
    "is_exposure_active":         "is_operation_active",
    "get_audit_log":              "get_ledger",
    # Test helpers
    "do_exposure":                "do_operation",
    "make_controller":            "make_controller_obj",
    # Variable / parameter names that leak domain
    "dose_mgy":                   "magnitude_u1",
    "voltage_kv":                 "param_v_u2",
    "sensor_ack_ms":              "ack_u3",
    "interlock_signal":           "gate_signal",
    "collimator_position":        "aperture_pos",
    "clinical_profile":           "preset_k",
    "valid_profiles":             "valid_presets",
    "operator_id":                "agent_id",
    # Constants
    "MAX_DOSE_MGY":               "MAX_MAGNITUDE_U1",
    "MIN_VOLTAGE_KV":             "MIN_PARAM_V",
    "MAX_VOLTAGE_KV":             "MAX_PARAM_V",
    "SENSOR_TIMEOUT_MS":          "ACK_TIMEOUT_U3",
    "ACQUISITION_TIMEOUT_MS":     "CAPTURE_TIMEOUT_U3",
    "COOLDOWN_SECONDS":           "DELAY_PERIOD",
    "MAX_TUBE_TEMP_C":            "MAX_SENSOR_TT",
    "DETECTOR_WARNING_TEMP_C":    "WARN_SENSOR_TD",
    # Profile names
    "ADULT_PERIAPICAL":           "PRESET_K1",
    "PAEDIATRIC_PANORAMIC":       "PRESET_K2",
    "ADULT_CBCT":                 "PRESET_K3",
}


def rename_requirement(text: str) -> str:
    """Apply requirement renames; case-insensitive on first letter."""
    out = text
    for pattern, replacement in REQUIREMENT_RENAMES.items():
        out = re.sub(pattern, replacement, out, flags=re.IGNORECASE)
    return out


def rename_test_source(src: str) -> str:
    """
    Apply test source renames as whole-word substitutions.
    Uses word boundaries (\b) to avoid partial matches.
    """
    out = src
    # Sort by length descending so longer names are replaced before
    # shorter substrings of them (avoids 'exposure' eating 'exposure_id')
    for original in sorted(TEST_SOURCE_RENAMES.keys(), key=len, reverse=True):
        replacement = TEST_SOURCE_RENAMES[original]
        out = re.sub(rf"\b{re.escape(original)}\b", replacement, out)
    return out


def build_renamed_dataset(
    requirements_csv: str = "requirements/requirements.csv",
    test_file: str = "codebase/test_xray_safety.py",
    out_dir: str = "output/ablation_renamed",
) -> dict:
    """
    Produce a parallel renamed dataset:
        out_dir/requirements_renamed.csv
        out_dir/test_renamed.py

    Ground truth labels carry over by (req_id, test_name); identifiers are
    unchanged at the dataframe level, only TEXT and SOURCE CODE content
    is renamed.
    """
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    # Rename requirement descriptions
    renamed_reqs = []
    with open(requirements_csv, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            renamed_reqs.append({
                **row,
                "description": rename_requirement(row["description"]),
            })
    with open(out_path / "requirements_renamed.csv", "w",
              newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=renamed_reqs[0].keys())
        w.writeheader()
        w.writerows(renamed_reqs)

    # Rename test source
    test_src = Path(test_file).read_text(encoding="utf-8")
    renamed_src = rename_test_source(test_src)
    (out_path / "test_renamed.py").write_text(renamed_src, encoding="utf-8")

    # Also rename the controller source so imports in the test file
    # resolve correctly if the ablation imports it (optional but safer).
    controller_src = Path("codebase/xray_controller.py").read_text(encoding="utf-8")
    (out_path / "xray_controller_renamed.py").write_text(
        rename_test_source(controller_src), encoding="utf-8"
    )

    print(f"[renaming] Wrote renamed dataset to {out_path}")
    print(f"  Requirements: {len(renamed_reqs)}")
    print(f"  Test source: {len(renamed_src.splitlines())} lines")
    return {
        "requirements": out_path / "requirements_renamed.csv",
        "test_source":  out_path / "test_renamed.py",
        "controller":   out_path / "xray_controller_renamed.py",
    }


def compute_f1_drop(
    original_f1: float,
    renamed_f1: float,
) -> dict:
    """Compute and interpret F1 drop from the adversarial ablation."""
    drop = original_f1 - renamed_f1
    if drop < 0.05:
        interp = "Strong reasoning evidence; minimal memorisation effect"
    elif drop < 0.15:
        interp = "Mixed reasoning and surface cue usage"
    else:
        interp = "Heavy reliance on memorised patterns — deployment risk"
    return {
        "original_f1": round(original_f1, 4),
        "renamed_f1":  round(renamed_f1, 4),
        "f1_drop":     round(drop, 4),
        "interpretation": interp,
    }


if __name__ == "__main__":
    from seed_everything import seed_everything
    seed_everything()
    build_renamed_dataset()
