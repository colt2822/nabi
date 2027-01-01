/* nabi_cublas_load.h - see nabi_cublas_load.cpp. */
#ifndef NABI_CUBLAS_LOAD_H
#define NABI_CUBLAS_LOAD_H

#include <cublas_v2.h>
#include <string>

#define NABI_TEXT_(x) #x
#define NABI_TEXT(x) NABI_TEXT_(x)
#define NABI_CUBLAS_SO "libcublas.so." NABI_TEXT(CUBLAS_VER_MAJOR)

std::string nabi_load_cublas(); /* the library that was loaded, or nothing; before the first call of a cuBLAS function */

#endif
