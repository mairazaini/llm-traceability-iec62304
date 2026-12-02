"""Synthetic dental X-ray controller (placeholder for traceability evaluation)."""

class DoseLimitExceededError(Exception):
    pass

class InterlockTriggeredError(Exception):
    pass

class InterExposureViolationError(Exception):
    pass

class DicomUIDError(Exception):
    pass

class XRayController:
    MAX_DOSE_ADULT_MGY = 3.0
    MIN_INTER_EXPOSURE_SECONDS = 60

    def enforce_dose_limit(self, cumulative_mgy, patient_type="adult"):
        if cumulative_mgy > self.MAX_DOSE_ADULT_MGY:
            raise DoseLimitExceededError(f"Dose {cumulative_mgy} exceeds limit")

    def check_interlock(self, exposure_ms, threshold_ms=10):
        if exposure_ms > threshold_ms:
            raise InterlockTriggeredError("Hardware interlock engaged")

    def validate_geometry(self, geometry_config):
        if not geometry_config.get("safe", False):
            return "ABORTED"
        return "READY"
