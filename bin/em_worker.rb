#!/usr/bin/env ruby
# frozen_string_literal: true

# ============================================================================
# em_worker.rb — Subprocess worker for parallel EM E-step
# ============================================================================
#
# This worker receives a chunk of utterances (via stdin as JSON) and computes:
#   1. Viterbi alignment for each utterance
#   2. Sufficient statistics (accumulators) for all phones/states/Gaussians
#
# Results are written to stdout as JSON:
#   { accumulators: {...}, total_log_likelihood: ..., utterance_count: ... }
#
# Communication protocol:
#   stdin  ← JSON with: model_path, utterance_indices, features_dir, phones_list
#   stdout → JSON with: accumulators, total_log_likelihood, utterance_count
#
# This allows true CPU parallelism by bypassing Ruby's GIL.
# ============================================================================

$LOAD_PATH.unshift(File.join(File.dirname(__FILE__), '..', 'lib'))

# Load native C extension if available
begin
  ext_dir = File.expand_path('../ext/ruby_speech_native', __dir__)
  $LOAD_PATH.unshift(ext_dir) unless $LOAD_PATH.include?(ext_dir)
  require 'ruby_speech_native'
  RUBY_SPEECH_NATIVE = true
rescue LoadError
  RUBY_SPEECH_NATIVE = false
end

require 'json'
require_relative '../lib/acoustic_model/gmm'
require_relative '../lib/acoustic_model/hmm'
require_relative '../lib/acoustic_model/trainer'
require_relative '../lib/utils/math_utils'

# Load binary .feat file — same format as FeatureCache#load_feature_file
# Header: [num_frames: uint32][dim: uint32] then num_frames*dim float64 LE
def load_feat_file(path)
  data = File.binread(path)
  num_frames, dim = data[0, 8].unpack('VV')
  raw = data[8, num_frames * dim * 8].unpack('E*')
  Array.new(num_frames) { |i| raw[i * dim, dim] }
end

# Read work specification from stdin
input = $stdin.read
spec = JSON.parse(input, symbolize_names: true)

model_path = spec[:model_path]
utterances = spec[:utterances]  # Array of { features: [...], phones: [...] }
config = spec[:config]

# Symbolize config keys
config = config.transform_keys(&:to_sym) if config.is_a?(Hash)
if config[:num_gaussians_schedule]
  config[:num_gaussians_schedule] = config[:num_gaussians_schedule].map { |s|
    s.transform_keys(&:to_sym)
  }
end

# Load model
model_data = JSON.parse(File.read(model_path), symbolize_names: true)
phone_hmms = {}
model_data[:phones].each do |phone_name, hmm_hash|
  phone_hmms[phone_name.to_s] = RubySpeech::AcousticModel::HMM.from_hash(hmm_hash)
end

feature_dim = model_data[:feature_dim]

# Create a trainer-like object to reuse alignment/accumulation code
# We build a minimal trainer with the loaded HMMs
trainer = RubySpeech::AcousticModel::Trainer.allocate
trainer.instance_variable_set(:@phone_hmms, phone_hmms)
trainer.instance_variable_set(:@feature_dim, feature_dim)
trainer.instance_variable_set(:@config, config)
trainer.instance_variable_set(:@boost_silence, spec[:boost_silence])

# Initialize accumulators
accumulators = {}
phone_hmms.each do |phone, hmm|
  accumulators[phone] = hmm.gmms.map { |gmm|
    {
      count: Array.new(gmm.num_components, 0.0),
      mean_sum: Array.new(gmm.num_components) { Array.new(feature_dim, 0.0) },
      var_sum: Array.new(gmm.num_components) { Array.new(feature_dim, 0.0) }
    }
  }
end

# Process utterances
total_log_likelihood = 0.0
utterance_count = 0

utterances.each do |utt|
  # Load features from binary .feat file (avoids 100+ MB JSON per worker)
  feat_path = utt[:feat_path]
  features = feat_path && File.exist?(feat_path.to_s) ? load_feat_file(feat_path) : utt[:features]
  phones = utt[:phones]
  next if features.nil? || features.empty? || phones.nil? || phones.empty?

  alignment, utt_ll = trainer.send(:embedded_viterbi_align, features, phones)
  next if alignment.nil?

  total_log_likelihood += utt_ll
  utterance_count += 1

  trainer.send(:accumulate_stats, accumulators, features, phones, alignment)
end

# Output results as JSON
result = {
  accumulators: accumulators,
  total_log_likelihood: total_log_likelihood,
  utterance_count: utterance_count
}

# Sanitize for JSON (handle Infinity/NaN)
def sanitize(obj)
  case obj
  when Float
    if obj.infinite? || obj.nan?
      obj.infinite? == 1 ? 1.0e+308 : (obj.infinite? == -1 ? -1.0e+308 : 0.0)
    else
      obj
    end
  when Array
    obj.map { |v| sanitize(v) }
  when Hash
    obj.transform_values { |v| sanitize(v) }
  else
    obj
  end
end

$stdout.write(JSON.generate(sanitize(result)))
