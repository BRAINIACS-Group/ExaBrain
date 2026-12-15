##
#  CMake script for the nonlinear-poro-viscoelasticity problem
##

# Set the name of the project and target:
SET(TARGET "nonlinear-poro-viscoelasticity")

# Declare all source files the target consists of. Here, this is only
# the one step-X.cc file, but as you expand your project you may wish
# to add other source files as well. If your project becomes much larger,
# you may want to either replace the following statement by something like
#  FILE(GLOB_RECURSE TARGET_SRC  "source/*.cc")
#  FILE(GLOB_RECURSE TARGET_INC  "include/*.h")
#  SET(TARGET_SRC ${TARGET_SRC}  ${TARGET_INC})
# or switch altogether to the large project CMakeLists.txt file discussed
# in the "CMake in user projects" page accessible from the "User info"
# page of the documentation.
SET(TARGET_SRC
  ${TARGET}.cc
  )

# Usually, you will not need to modify anything beyond this point...
#Search for required deal.II version
CMAKE_MINIMUM_REQUIRED(VERSION 3.5)

FIND_PACKAGE(deal.II 9.1 QUIET
  HINTS ${deal.II_DIR} ${DEAL_II_DIR} ../ ../../ $ENV{DEAL_II_DIR}
  )
IF(NOT ${deal.II_FOUND})
  MESSAGE(FATAL_ERROR "\n"
    "*** Could not locate a (sufficiently recent) version of deal.II. ***\n\n"
    "You may want to either pass a flag -DDEAL_II_DIR=/path/to/deal.II to cmake\n"
    "or set an environment variable \"DEAL_II_DIR\" that contains this path."
    )
ENDIF()
SET(DEAL_II_CXX_FLAGS_RELEASE "${DEAL_II_CXX_FLAGS_RELEASE} -O3")


# Are all dependencies fullfilled?
IF(NOT DEAL_II_WITH_MPI       OR
   NOT DEAL_II_WITH_TRILINOS  OR
   NOT DEAL_II_TRILINOS_WITH_SACADO)
  MESSAGE(FATAL_ERROR "
Error! The deal.II library found at ${DEAL_II_PATH} was not configured with
    DEAL_II_WITH_MPI = ON
    DEAL_II_WITH_TRILINOS = ON
    DEAL_II_TRILINOS_WITH_SACADO = ON
One or all of these are OFF in your installation but are required for this code gallery example."
    )
ENDIF()

DEAL_II_INITIALIZE_CACHED_VARIABLES()

SET (CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -march=native")
PROJECT(${TARGET})
DEAL_II_INVOKE_AUTOPILOT()

# Regression tests (run with "ctest" in the build directory)
ENABLE_TESTING()
FOREACH(_solver MumpsDirect BLRNewt)
  ADD_TEST(NAME regression_small_${_solver}
    COMMAND ${CMAKE_SOURCE_DIR}/tests/run_regression.sh $<TARGET_FILE:${TARGET}> ${_solver}
            ${CMAKE_BINARY_DIR}/tests/${_solver} ${DEAL_II_MPIEXEC} ${DEAL_II_MPIEXEC_NUMPROC_FLAG} 2)
ENDFOREACH()
