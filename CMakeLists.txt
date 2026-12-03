cmake_minimum_required(VERSION 3.16.3)

project(ImplantPlanner)

#-----------------------------------------------------------------------------
# Extension meta-information
set(EXTENSION_HOMEPAGE "https://github.com/MHAT123/implant-planner")
set(EXTENSION_CATEGORY "Dental")
set(EXTENSION_CONTRIBUTORS "Mohammad")
set(EXTENSION_DESCRIPTION "Personal CBCT import, automatic segmentation and implant planning.")
set(EXTENSION_DEPENDS "DentalSegmentator")

#-----------------------------------------------------------------------------
find_package(Slicer REQUIRED)
include(${Slicer_USE_FILE})

add_subdirectory(ImplantPlanner)

#-----------------------------------------------------------------------------
include(${Slicer_EXTENSION_GENERATE_CONFIG})
include(${Slicer_EXTENSION_CPACK})
