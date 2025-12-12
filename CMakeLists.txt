cmake_minimum_required(VERSION 3.10)
project(OpenVINO_OpenCV_Inference)

# C++ 표준 설정
set(CMAKE_CXX_STANDARD 14)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# OpenCV 찾기
find_package(OpenCV REQUIRED)

# 포함 디렉토리
include_directories(${OpenCV_INCLUDE_DIRS})

# 실행 파일 생성
add_executable(openvino_opencv_inference openvino_opencv_inference.cpp)

# 라이브러리 링크
target_link_libraries(openvino_opencv_inference ${OpenCV_LIBS})

# 컴파일 옵션
if(CMAKE_COMPILER_IS_GNUCXX OR CMAKE_CXX_COMPILER_ID MATCHES "Clang")
    target_compile_options(openvino_opencv_inference PRIVATE -Wall -Wextra)
endif()
