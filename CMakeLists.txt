cmake_minimum_required(VERSION 3.5)
project(cpm_lab_dpc_core)

# Find dependencies
find_package(ament_cmake REQUIRED)
find_package(ament_cmake_python REQUIRED)
find_package(rclpy REQUIRED)

# Install Python modules - this installs the cpm_lab_dpc_core package
ament_python_install_package(${PROJECT_NAME})

# Also install the other Python modules your DPC code needs
# These are at the root level of your package
install(DIRECTORY
  controller
  dataset
  util
  reference
  experiment
  experiment_logging
  data
  DESTINATION ${PYTHON_INSTALL_DIR}
  PATTERN "*.pyc" EXCLUDE
  PATTERN "__pycache__" EXCLUDE
  PATTERN "*.egg-info" EXCLUDE
)

# Install Python executables
install(PROGRAMS
  cpm_lab_dpc_core/ros/dpc_service_node.py
  DESTINATION lib/${PROJECT_NAME}
  RENAME dpc_service_node
)

ament_package()
