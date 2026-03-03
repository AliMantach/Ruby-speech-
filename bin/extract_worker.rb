#!/usr/bin/env ruby
# frozen_string_literal: true

# ============================================================================
# Feature Extraction Worker — runs as a subprocess for true parallelism
# ============================================================================
# Called by extract_features.rb. Each worker process has its own GIL,
# enabling real CPU parallelism for MFCC extraction.
#
# Usage (internal):
#   ruby bin/extract_worker.rb <batch_file> <output_dir>
#
# The batch_file is a JSON file containing:
#   { "mfcc_config": {...}, "utterances": [{id, audio_path, transcript, speaker}, ...] }
#
# Outputs:
#   - .feat files in output_dir
#   - results JSON on stdout (for parent process to parse)
# ============================================================================

$LOAD_PATH.unshift(File.join(File.dirname(__FILE__), '..', 'lib'))
require 'ruby_speech'
require 'json'

batch_file = ARGV[0]
output_dir = ARGV[1]

batch = JSON.parse(File.read(batch_file), symbolize_names: true)
mfcc_config = batch[:mfcc_config]
utterances = batch[:utterances]

extractor = RubySpeech::Features::MFCC.new(mfcc_config)

results = []
utterances.each do |utt|
  begin
    samples = RubySpeech::DatasetLoaders::LibriSpeech.load_audio(utt[:audio_path])
    next if samples.nil? || samples.empty?

    features = extractor.extract(samples)
    next if features.empty?

    # Save .feat file
    feat_filename = "#{utt[:id]}.feat"
    feat_path = File.join(output_dir, feat_filename)

    num_frames = features.length
    dim = features.first.length
    File.open(feat_path, 'wb') do |f|
      f.write([num_frames, dim].pack('VV'))
      features.each { |frame| f.write(frame.pack('E*')) }
    end

    results << {
      id: utt[:id],
      feat_file: feat_filename,
      num_frames: num_frames,
      transcript: utt[:transcript],
      speaker: utt[:speaker]
    }
  rescue StandardError => e
    results << { id: utt[:id], error: e.message }
  end
end

# Output results as JSON on stdout (parent reads this)
$stdout.write(JSON.generate(results))
