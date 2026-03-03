# frozen_string_literal: true
# ============================================================================
# extconf.rb — Build configuration for RubySpeech native C extension
#
# Builds a shared library (ruby_speech_native.so/.dll) that Ruby loads via
# `require 'ruby_speech_native'`. Enables:
#   - O3 / AVX optimizations for the hot GMM/Viterbi math loops
#   - OpenMP for multi-core parallelism (EM E-step, GMM components)
#   - fast-math for SIMD-friendly floating-point code
#
# Build:
#   cd ext/ruby_speech_native && ruby extconf.rb && make
# Or from project root:
#   ruby ext/ruby_speech_native/extconf.rb && make -C ext/ruby_speech_native
# ============================================================================

require 'mkmf'

# ── Detect compiler and set flags ────────────────────────────────────────────
is_msvc   = RUBY_PLATFORM =~ /mswin/
is_mingw  = RUBY_PLATFORM =~ /mingw|cygwin/
is_unix   = !is_msvc && !is_mingw

if is_msvc
  # Microsoft Visual C++
  $CFLAGS  += ' /O2 /openmp /GL /fp:fast /W3'
  $LDFLAGS += ' /LTCG'
else
  # GCC or Clang (Linux, macOS, MinGW on Windows)
  omp_flag = '-fopenmp'
  opt_flags = '-O3 -ffast-math'
  # -march=native only for non-cross builds
  opt_flags += ' -march=native' if is_unix

  $CFLAGS  += " #{opt_flags} #{omp_flag} -std=c99 -Wall -Wno-unused-function"
  $LDFLAGS += " #{omp_flag}"

  # Link math library on Unix
  have_library('m') if is_unix
end

# ── Check for required headers ────────────────────────────────────────────────
have_header('math.h')   or abort 'math.h not found'
have_header('stdlib.h') or abort 'stdlib.h not found'
have_header('string.h') or abort 'string.h not found'
have_header('float.h')  or abort 'float.h not found'

# OpenMP is optional — code falls back gracefully if unavailable
$defs << '-DHAVE_OPENMP' if have_header('omp.h')

# ── Source files to compile ───────────────────────────────────────────────────
# mkmf will compile all *.c in this directory automatically
$srcs = %w[
  ruby_speech_native.c
  math_native.c
  gmm_native.c
  viterbi_native.c
  mfcc_native.c
  decoder_native.c
]

# ── Generate Makefile ─────────────────────────────────────────────────────────
create_makefile('ruby_speech_native')
