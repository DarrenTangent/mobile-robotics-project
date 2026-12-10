cmake_minimum_required(VERSION 3.8)
project(mapping_package)

find_package(ament_cmake REQUIRED)
find_package(ament_cmake_python REQUIRED)

# Pure-Python library in mapping_package/.
# Importable as mapping_package.<module> by scripts and tests.
ament_python_install_package(${PROJECT_NAME})

# Node scripts: add each one here in the step that creates it.
install(PROGRAMS
  scripts/premap_builder_node.py
  scripts/premap_process.py
  scripts/live_map_node.py
  scripts/viewpoint_node.py
  DESTINATION lib/${PROJECT_NAME}
)

# Config and launch folders.  Only list folders that hold files: git does not
# keep empty folders, so listing an empty one breaks the build on a fresh clone.
install(DIRECTORY config launch
  DESTINATION share/${PROJECT_NAME}
)

if(BUILD_TESTING)
  # flake8, pep257, copyright, xmllint, lint_cmake
  find_package(ament_lint_auto REQUIRED)
  ament_lint_auto_find_test_dependencies()

  # Unit tests: uncomment once the first test file exists.
  find_package(ament_cmake_pytest REQUIRED)
  ament_add_pytest_test(unit_tests test TIMEOUT 120)
endif()

ament_package()
