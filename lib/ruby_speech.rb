# frozen_string_literal: true

# ============================================================================
# RubySpeech — Speech Recognition Engine
# ============================================================================
# Main require file. Load this to access all modules.
#
# Native C extension:
#   If the compiled extension (ruby_speech_native.so/.dll) exists in
#   ext/ruby_speech_native/, it is loaded automatically and all hot-path
#   math is routed through optimized C + OpenMP.  Falls back to pure Ruby
#   transparently if the extension has not been built yet.
#
#   Build once from the project root:
#     cd ext/ruby_speech_native && ruby extconf.rb && make
# ============================================================================

# ── Try to load the native C extension ───────────────────────────────────────
# Search order: ext/ruby_speech_native/ then standard $LOAD_PATH
begin
  ext_dir = File.expand_path('../../ext/ruby_speech_native', __FILE__)
  $LOAD_PATH.unshift(ext_dir) unless $LOAD_PATH.include?(ext_dir)
  require 'ruby_speech_native'
  RUBY_SPEECH_NATIVE = true
rescue LoadError
  # Native extension not built yet — pure Ruby fallback is used automatically
  RUBY_SPEECH_NATIVE = false
end

# Configuration
require_relative 'configuration'

# Utilities
require_relative 'utils/math_utils'

# Feature extraction
require_relative 'features/mfcc'
require_relative 'features/feature_cache'

# Acoustic model
require_relative 'acoustic_model/gmm'
require_relative 'acoustic_model/hmm'
require_relative 'acoustic_model/trainer'

# Language model
require_relative 'language_model/ngram'

# Pronunciation dictionary
require_relative 'dictionary/pronunciation_dictionary'

# Decoder
require_relative 'decoder/viterbi_decoder'

# Audio capture
require_relative 'audio/microphone'

# Dataset loaders
require_relative 'dataset_loaders/librispeech_loader'
require_relative 'dataset_loaders/timit_loader'
require_relative 'dataset_loaders/lm_corpus_loader'

module RubySpeech
  VERSION = "0.1.0"

  # Reports whether the C native extension is loaded
  def self.native?
    defined?(RUBY_SPEECH_NATIVE) && RUBY_SPEECH_NATIVE
  end
end
