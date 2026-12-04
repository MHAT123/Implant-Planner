set(MODULE_NAME ImplantPlanner)

set(MODULE_PYTHON_SCRIPTS
  ${MODULE_NAME}.py
  ${MODULE_NAME}Lib/__init__.py
  ${MODULE_NAME}Lib/report.py
  ${MODULE_NAME}Lib/dicom_check.py
  ${MODULE_NAME}Lib/stl_check.py
  ${MODULE_NAME}Lib/xray_check.py
  ${MODULE_NAME}Lib/segmentation_check.py
  ${MODULE_NAME}Lib/pipeline.py
  ${MODULE_NAME}Lib/models.py
  ${MODULE_NAME}Lib/arch.py
  ${MODULE_NAME}Lib/reformat.py
  ${MODULE_NAME}Lib/measure.py
  ${MODULE_NAME}Lib/headless.py
  ${MODULE_NAME}Lib/headless_stages.py
  ${MODULE_NAME}Lib/metrics.py
  ${MODULE_NAME}Lib/registration.py
  ${MODULE_NAME}Lib/registration_slicer.py
  ${MODULE_NAME}Lib/xray_display.py
  ${MODULE_NAME}Lib/xray_import.py
  ${MODULE_NAME}Lib/guide.py
  ${MODULE_NAME}Lib/implant_library.py
  ${MODULE_NAME}Lib/placement.py
  ${MODULE_NAME}Lib/ui/__init__.py
  ${MODULE_NAME}Lib/ui/theme.py
  ${MODULE_NAME}Lib/ui/hooks.py
  ${MODULE_NAME}Lib/ui/widgets.py
  ${MODULE_NAME}Lib/ui/shell.py
  ${MODULE_NAME}Lib/ui/slicer_layout.py
  ${MODULE_NAME}Lib/ui/integration.py
  )

set(MODULE_PYTHON_RESOURCES
  Resources/safety_margins.json
  Resources/neodent_gm_helix.json
  Resources/guide_sleeves.json
  )

slicerMacroBuildScriptedModule(
  NAME ${MODULE_NAME}
  SCRIPTS ${MODULE_PYTHON_SCRIPTS}
  RESOURCES ${MODULE_PYTHON_RESOURCES}
  WITH_GENERIC_TESTS
  )

slicerMacroBuildScriptedModule(
  NAME ImplantPlannerViewer
  SCRIPTS ImplantPlannerViewer.py
  WITH_GENERIC_TESTS
  )
