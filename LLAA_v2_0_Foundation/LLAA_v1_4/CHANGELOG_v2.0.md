# LLAA v2.0 foundation — changes
- Renamed canvas calibration property to `pixel_spacing`; this fixes its collision with QGraphicsView.scale() and restores zoom controls.
- Added pointer-centred wheel zoom, button zoom and zoom bounds.
- Removed opaque black label backing from interactive overlays and image exports.
- Annotated PNG and DOCX image now include a measurement summary in a separate footer; clean-image export added.
- Added conservative feature-based 2–3 exposure stitching with confidence reporting and geometric guardrails.
- Added explicit PixelSpacing consistency checks and withheld calibration when inconsistent/missing.
- Added Windows BAT/PowerShell launcher with process-scoped execution-policy bypass before venv activation.
- Added synthetic stitching tests.
