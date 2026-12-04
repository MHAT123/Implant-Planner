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
