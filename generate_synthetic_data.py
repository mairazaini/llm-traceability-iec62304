"""
generate_synthetic_data.py
─────────────────────────────────────────────────────────────────────────────
One-time synthetic dataset generator for the dental imaging traceability study.

Produces three files:
    requirements/requirements.csv   — 40 requirements (5 Class C, 10 B, 25 A)
    requirements/ground_truth.csv   — 1,000-pair Cartesian product, 35 TRUE links
    codebase/test_xray_safety.py    — 25 pytest functions

This script is NOT part of the pipeline. It builds the raw materials once.
"""
import csv
import os
from pathlib import Path

os.makedirs("requirements", exist_ok=True)
os.makedirs("codebase", exist_ok=True)

# ── 40 requirements ────────────────────────────────────────────────────────
REQUIREMENTS = [
    # Class C (5) — DSFT-001..005
    ("DSFT-001", "C", "The software shall enforce a maximum cumulative radiation dose limit of 3.0 mGy per imaging session for adult patients in accordance with IEC 60601-1-3, and a reduced limit for paediatric patients."),
    ("DSFT-002", "C", "The software shall clamp single-exposure time and engage a hardware radiation interlock relay if any exposure command exceeds the configured time threshold by more than 10 ms."),
    ("DSFT-003", "C", "The software shall raise a DAP_DRL_EXCEEDED alert and display an error notification when the dose-area product exceeds the diagnostic reference level."),
    ("DSFT-004", "C", "The software shall abort exposure and enter an ABORTED state, logging a CRITICAL audit event, when an unsafe geometry configuration is detected."),
    ("DSFT-005", "C", "The software shall enforce a minimum paediatric inter-exposure interval of 60 seconds and raise an InterExposureViolationError on any earlier repeat exposure."),
    # Class B (10) — DSFT-006..015
    ("DSFT-006", "B", "The software shall verify pixel spacing calibration accuracy to within plus or minus 0.05 mm of the phantom reference value before saving an image."),
    ("DSFT-007", "B", "The software shall ensure all DICOM Type 1 attributes defined in PS3.3 are present and non-empty in every exported study."),
    ("DSFT-008", "B", "The software shall clamp contrast-enhanced output pixel values to the range 0 to 4095 inclusive."),
    ("DSFT-009", "B", "The software shall achieve a signal-to-noise ratio of at least 20 dB measured on the CDMAM phantom after noise reduction."),
    ("DSFT-010", "B", "The software shall normalise image brightness so that the mean pixel intensity falls within the window 120 to 135."),
    ("DSFT-011", "B", "The software shall flag any image region whose intensity exceeds the mean plus three standard deviations as a potential artifact."),
    ("DSFT-012", "B", "The software shall measure inter-point distances to an accuracy of plus or minus 0.5 mm using the calibrated measurement tool."),
    ("DSFT-013", "B", "The software shall achieve a histogram equalisation flatness coefficient of at least 0.85 after processing."),
    ("DSFT-014", "B", "The software shall accept valid intraoral SOP Class UIDs and reject unknown UIDs with a DicomUIDError."),
    ("DSFT-015", "B", "The software shall export images in DICOM Part 10 compliant format with a valid file meta information header and Transfer Syntax UID."),
    # Class A (25) — DSFT-016..040
    ("DSFT-016", "A", "The software shall record LOGIN and LOGOUT events for every operator session in the audit log."),
    ("DSFT-017", "A", "The software shall expire an operator session after a configurable idle timeout period."),
    ("DSFT-018", "A", "The software shall display an error notification to the operator within 500 ms of an error condition arising."),
    ("DSFT-019", "A", "The software shall validate that patient identifiers contain only alphanumeric characters and hyphens, rejecting special characters."),
    ("DSFT-020", "A", "The software shall accept study dates only in ISO 8601 format and reject dd/mm/yyyy input."),
    ("DSFT-021", "A", "The software shall limit series description text to a maximum length consistent with the DICOM long string value representation."),
    ("DSFT-022", "A", "The software shall populate the image orientation DICOM tag and include it in every exported study."),
    ("DSFT-023", "A", "The software shall clamp the user zoom factor to the range 0.10 to 10.00."),
    ("DSFT-024", "A", "The software shall persist user annotations across sessions and include them in exported studies."),
    ("DSFT-025", "A", "The software shall support image export to 8-bit greyscale PNG format."),
    ("DSFT-026", "A", "The software shall display application version and build information in the About dialogue."),
    ("DSFT-027", "A", "The software shall support loadable language packs for the user interface."),
    ("DSFT-028", "A", "The software shall enforce a minimum supported screen resolution at startup."),
    ("DSFT-029", "A", "The software shall format print output to a standardised page layout."),
    ("DSFT-030", "A", "The software shall retain backups for a minimum of 90 days."),
    ("DSFT-031", "A", "The software shall raise an alert if an SMTP backup notification fails to send."),
    ("DSFT-032", "A", "The software shall allow operators to configure keyboard shortcuts."),
    ("DSFT-033", "A", "The software shall log all configuration changes with a timestamp and operator identifier."),
    ("DSFT-034", "A", "The software shall provide configurable measurement presets."),
    ("DSFT-035", "A", "The software shall display progress indicators for long-running operations such as measurement and export."),
    ("DSFT-036", "A", "The software shall provide context-sensitive help accessible via the F1 key."),
    ("DSFT-037", "A", "The software shall support study export to PDF format."),
    ("DSFT-038", "A", "The software shall enforce role-based access control for administrative functions."),
    ("DSFT-039", "A", "The software shall record both session timeout and audit log events for compliance review."),
    ("DSFT-040", "A", "The software shall complete application startup within a defined maximum startup time."),
]

# ── 25 test function names ──────────────────────────────────────────────────
TEST_NAMES = [
    "test_dose_within_limit_adult", "test_dose_within_limit_child",
    "test_exposure_time_clamp", "test_radiation_interlock_hardware",
    "test_dap_alert_raised", "test_paediatric_inter_exposure_interval",
    "test_unsafe_geometry_abort", "test_pixel_spacing_calibration_accuracy",
    "test_dicom_header_type1_attributes", "test_contrast_enhancement_range",
    "test_noise_reduction_snr", "test_brightness_normalisation_mean",
    "test_artifact_detection_threshold", "test_measurement_tool_distance_accuracy",
    "test_histogram_equalisation_flatness", "test_dicom_sop_class_uid_accepted",
    "test_dicom_sop_class_uid_rejected", "test_export_format_dicom",
    "test_export_format_png", "test_audit_log_write",
    "test_user_session_timeout", "test_error_notification_display",
    "test_patient_id_validation", "test_study_date_format",
    "test_zoom_factor_bounds",
]

# ── 35 TRUE links (req_id, test_name) ──────────────────────────────────────
TRUE_LINKS = [
    ("DSFT-001", "test_dose_within_limit_adult"),
    ("DSFT-001", "test_dose_within_limit_child"),
    ("DSFT-002", "test_exposure_time_clamp"),
    ("DSFT-002", "test_radiation_interlock_hardware"),
    ("DSFT-003", "test_dap_alert_raised"),
    ("DSFT-003", "test_error_notification_display"),
    ("DSFT-004", "test_unsafe_geometry_abort"),
    ("DSFT-004", "test_audit_log_write"),
    ("DSFT-005", "test_paediatric_inter_exposure_interval"),
    ("DSFT-006", "test_pixel_spacing_calibration_accuracy"),
    ("DSFT-007", "test_dicom_header_type1_attributes"),
    ("DSFT-007", "test_dicom_sop_class_uid_accepted"),
    ("DSFT-008", "test_contrast_enhancement_range"),
    ("DSFT-009", "test_noise_reduction_snr"),
    ("DSFT-010", "test_brightness_normalisation_mean"),
    ("DSFT-011", "test_artifact_detection_threshold"),
    ("DSFT-012", "test_measurement_tool_distance_accuracy"),
    ("DSFT-013", "test_histogram_equalisation_flatness"),
    ("DSFT-014", "test_dicom_sop_class_uid_accepted"),
    ("DSFT-014", "test_dicom_sop_class_uid_rejected"),
    ("DSFT-015", "test_export_format_dicom"),
    ("DSFT-016", "test_audit_log_write"),
    ("DSFT-016", "test_user_session_timeout"),
    ("DSFT-017", "test_user_session_timeout"),
    ("DSFT-018", "test_error_notification_display"),
    ("DSFT-019", "test_patient_id_validation"),
    ("DSFT-020", "test_study_date_format"),
    ("DSFT-022", "test_dicom_header_type1_attributes"),
    ("DSFT-022", "test_export_format_dicom"),
    ("DSFT-023", "test_zoom_factor_bounds"),
    ("DSFT-024", "test_export_format_dicom"),
    ("DSFT-025", "test_export_format_png"),
    ("DSFT-035", "test_measurement_tool_distance_accuracy"),
    ("DSFT-039", "test_audit_log_write"),
    ("DSFT-039", "test_user_session_timeout"),
]
TRUE_SET = set(TRUE_LINKS)

# ── write requirements.csv ─────────────────────────────────────────────────
with open("requirements/requirements.csv", "w", newline="", encoding="utf-8") as f:
    w = csv.writer(f)
    w.writerow(["req_id", "risk_class", "description"])
    for rid, rc, desc in REQUIREMENTS:
        w.writerow([rid, rc, desc])

# ── write ground_truth.csv (full 40 x 25 = 1000 Cartesian product) ─────────
with open("requirements/ground_truth.csv", "w", newline="", encoding="utf-8") as f:
    w = csv.writer(f)
    w.writerow(["req_id", "test_name", "link_valid"])
    for rid, rc, desc in REQUIREMENTS:
        for tname in TEST_NAMES:
            valid = "TRUE" if (rid, tname) in TRUE_SET else "FALSE"
            w.writerow([rid, tname, valid])

# ── write codebase/test_xray_safety.py (25 test functions) ─────────────────
test_file = ['"""Synthetic dental imaging safety test suite (25 tests)."""', "import pytest", ""]
docstrings = {
    "test_dose_within_limit_adult": "Adult cumulative dose stays within 3.0 mGy limit.",
    "test_dose_within_limit_child": "Paediatric cumulative dose stays within reduced limit.",
    "test_exposure_time_clamp": "Exposure time is clamped; InterlockTriggeredError on 10 ms overrun.",
    "test_radiation_interlock_hardware": "Hardware interlock relay engages on exposure overrun.",
    "test_dap_alert_raised": "DAP_DRL_EXCEEDED alert is emitted when dose-area product is high.",
    "test_paediatric_inter_exposure_interval": "InterExposureViolationError raised on sub-60s repeat.",
    "test_unsafe_geometry_abort": "Unsafe geometry triggers ABORTED state and CRITICAL event.",
    "test_pixel_spacing_calibration_accuracy": "Pixel spacing within +/- 0.05 mm of phantom reference.",
    "test_dicom_header_type1_attributes": "No DICOM Type 1 attributes are missing.",
    "test_contrast_enhancement_range": "Contrast output pixels stay within [0, 4095].",
    "test_noise_reduction_snr": "SNR is at least 20 dB on the CDMAM phantom.",
    "test_brightness_normalisation_mean": "Normalised mean intensity falls within [120, 135].",
    "test_artifact_detection_threshold": "Injected artifact region exceeding mean+3sigma is flagged.",
    "test_measurement_tool_distance_accuracy": "Distance measured to +/- 0.5 mm accuracy.",
    "test_histogram_equalisation_flatness": "Histogram flatness coefficient is at least 0.85.",
    "test_dicom_sop_class_uid_accepted": "Valid intraoral SOP Class UID is accepted.",
    "test_dicom_sop_class_uid_rejected": "Unknown SOP Class UID raises DicomUIDError.",
    "test_export_format_dicom": "Exported DICOM has valid file meta and Transfer Syntax UID.",
    "test_export_format_png": "PNG export is 8-bit greyscale (mode L).",
    "test_audit_log_write": "LOGIN and LOGOUT events are written to the audit log.",
    "test_user_session_timeout": "Session expires after the idle timeout.",
    "test_error_notification_display": "Error notification appears within 500 ms.",
    "test_patient_id_validation": "Patient ID accepts alphanumeric-hyphen, rejects special chars.",
    "test_study_date_format": "Study date accepts ISO 8601, rejects dd/mm/yyyy.",
    "test_zoom_factor_bounds": "Zoom factor outside [0.10, 10.00] is clamped.",
}
for tname in TEST_NAMES:
    doc = docstrings.get(tname, "Synthetic test.")
    test_file.append(f"def {tname}():")
    test_file.append(f'    """{doc}"""')
    test_file.append(f"    assert True  # synthetic placeholder for traceability evaluation")
    test_file.append("")

with open("codebase/test_xray_safety.py", "w", encoding="utf-8") as f:
    f.write("\n".join(test_file))

print("[generate] requirements/requirements.csv written:", len(REQUIREMENTS), "requirements")
print("[generate] requirements/ground_truth.csv written:", len(REQUIREMENTS) * len(TEST_NAMES), "pairs,", len(TRUE_LINKS), "TRUE links")
print("[generate] codebase/test_xray_safety.py written:", len(TEST_NAMES), "test functions")
