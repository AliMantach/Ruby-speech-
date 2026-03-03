#!/usr/bin/env ruby
# frozen_string_literal: true
$stdout.sync = true

# ============================================================================
# Experiment 5: Vosk Pre-trained Model — LibriSpeech Evaluation
# ============================================================================
# Evaluates a pre-trained Vosk/Kaldi model on LibriSpeech dev-clean.
# Compares with our custom GMM-HMM pipeline (Experiment 4).
#
# Model: vosk-model-small-en-us-0.15 (Kaldi nnet3, ~40 MB, ~9.85% WER)
# Audio: LibriSpeech dev-clean (same test set as Experiment 4)
#
# Usage:
#   ruby bin/exp5_vosk_librispeech.rb
#   ruby bin/exp5_vosk_librispeech.rb --max=100
#   ruby bin/exp5_vosk_librispeech.rb --model=models/vosk/vosk-model-en-us-0.22
# ============================================================================

$LOAD_PATH.unshift(File.join(File.dirname(__FILE__), '..', 'lib'))
require 'ruby_speech'
require_relative '../lib/vosk/vosk_ffi'
require_relative '../lib/dataset_loaders/librispeech_loader'
require 'fileutils'

# ── Parameters ────────────────────────────────────────────────────────────
MAX_TEST   = 50
MODEL_NAME = 'vosk-model-small-en-us-0.15'

# Parse args
model_path = nil
ARGV.each do |arg|
  case arg
  when /^--max=(\d+)/   then MAX_TEST = $1.to_i
  when /^--model=(.+)/  then model_path = $1
  end
end

model_path ||= File.expand_path("../models/vosk/#{MODEL_NAME}", __dir__)

# ── WER computation (Levenshtein on words) ────────────────────────────────
def compute_wer(ref_words, hyp_words)
  n = ref_words.length
  m = hyp_words.length
  d = Array.new(n + 1) { Array.new(m + 1, 0) }
  (0..n).each { |i| d[i][0] = i }
  (0..m).each { |j| d[0][j] = j }
  (1..n).each do |i|
    (1..m).each do |j|
      cost = ref_words[i - 1].downcase == hyp_words[j - 1].downcase ? 0 : 1
      d[i][j] = [d[i - 1][j] + 1, d[i][j - 1] + 1, d[i - 1][j - 1] + cost].min
    end
  end
  errors = d[n][m]
  wer = n > 0 ? (errors.to_f / n * 100).round(1) : 0.0
  { wer: wer, errors: errors, ref_len: n }
end

# ============================================================================
# MAIN
# ============================================================================
puts "=" * 78
puts "  Experiment 5: Vosk Pre-trained Model — LibriSpeech dev-clean"
puts "  Model: #{File.basename(model_path)}"
puts "  Test utterances: #{MAX_TEST}"
puts "=" * 78

# ── Check model ──────────────────────────────────────────────────────────
unless File.directory?(model_path)
  puts "  ERROR: Vosk model not found at #{model_path}"
  puts "  Download: https://alphacephei.com/vosk/models"
  exit 1
end

# ── Load Vosk model ──────────────────────────────────────────────────────
Vosk.set_log_level(-1)

puts "\n  Loading Vosk model..."
t0 = Process.clock_gettime(Process::CLOCK_MONOTONIC)
model = Vosk::Model.new(model_path)
t1 = Process.clock_gettime(Process::CLOCK_MONOTONIC)
puts "  Model loaded in #{(t1 - t0).round(1)}s"

# ── Load LibriSpeech test data ───────────────────────────────────────────
libri_path = File.expand_path('../data/audio/librispeech', __dir__)
puts "\n  Loading LibriSpeech dev-clean (max #{MAX_TEST})..."
test_loader = RubySpeech::DatasetLoaders::LibriSpeech.new(libri_path, subsets: ['dev-clean'])
test_loader.load(max_utterances: MAX_TEST)

test = test_loader.utterances.map do |utt|
  {
    id: utt[:id],
    path: utt[:audio_path],
    transcript: utt[:transcript],
    words: utt[:transcript].split,
    speaker: utt[:speaker]
  }
end

test_speakers = test.map { |u| u[:speaker] }.uniq
puts "  Test: #{test.size} utterances (#{test_speakers.size} speakers)"

# ── Decode test utterances ───────────────────────────────────────────────
puts "\n  Decoding #{test.size} utterances with Vosk..."
puts "  #{'=' * 120}"
puts "  %-4s  %-18s  %-40s  %-40s  %s" % ['#', 'ID', 'REFERENCE', 'HYPOTHESIS', 'WER']
puts "  #{'=' * 120}"

total_errors = 0
total_ref_words = 0
per_utt_results = []

t0 = Process.clock_gettime(Process::CLOCK_MONOTONIC)

test.each_with_index do |utt, idx|
  ref_text = utt[:transcript]
  ref_words = ref_text.split

  begin
    result = Vosk.recognize_file(model, utt[:path], words: false)
    hyp_text = result['text'] || ''
  rescue => e
    puts "  %-4d  %-18s  ERROR: #{e.message}" % [idx + 1, utt[:id]]
    hyp_text = ''
  end

  hyp_words = hyp_text.split
  wer = compute_wer(ref_words, hyp_words)

  total_errors    += wer[:errors]
  total_ref_words += wer[:ref_len]

  ref_display = ref_text.length > 38 ? ref_text[0..35] + '...' : ref_text
  hyp_display = hyp_text.length > 38 ? hyp_text[0..35] + '...' : hyp_text

  puts "  %-4d  %-18s  %-40s  %-40s  %d%%" % [
    idx + 1, utt[:id], ref_display, hyp_display, wer[:wer]
  ]

  per_utt_results << {
    id: utt[:id],
    ref: ref_text,
    hyp: hyp_text,
    wer: wer[:wer],
    errors: wer[:errors],
    ref_len: wer[:ref_len]
  }
end

t1 = Process.clock_gettime(Process::CLOCK_MONOTONIC)
decode_time = (t1 - t0).round(1)

puts "  #{'=' * 120}"

# ── Overall results ──────────────────────────────────────────────────────
overall_wer = total_ref_words > 0 ? (total_errors.to_f / total_ref_words * 100).round(1) : 0.0
overall_acc = (100.0 - overall_wer).round(1)

puts ""
puts "  +==================================================================+"
puts "  |  RESULTS — Vosk Pre-trained Model                               |"
puts "  +==================================================================+"
puts "  |  Word Error Rate (WER):  %-6s                                |" % "#{overall_wer}%"
puts "  |  Word Accuracy:          %-6s                                |" % "#{overall_acc}%"
puts "  |  Total errors:           %-6d / %-6d ref words              |" % [total_errors, total_ref_words]
puts "  |  Utterances decoded:     %-6d                                |" % test.size
puts "  +------------------------------------------------------------------+"
puts "  |  TIMING                                                          |"
puts "  |  Decoding:           #{decode_time}s (#{(decode_time / test.size).round(2)}s/utt)#{' ' * [1, 30 - decode_time.to_s.length].max}|"
puts "  +------------------------------------------------------------------+"
puts "  |  MODEL                                                           |"
puts "  |  Vosk model: %-50s|" % File.basename(model_path)
puts "  |  Type: Kaldi nnet3 chain (DNN-HMM)                              |"
puts "  +------------------------------------------------------------------+"
puts "  |  COMPARISON WITH EXPERIMENT 4 (Custom GMM-HMM)                   |"
puts "  |  Exp4 WER:  98.5%  (monophone GMM-HMM, 5K train, 16G)          |"
puts "  |  Exp5 WER:  %-6s (Vosk pre-trained DNN-HMM)                 |" % "#{overall_wer}%"
puts "  +==================================================================+"

# ── Save results ─────────────────────────────────────────────────────────
results_dir = File.expand_path('../results', __dir__)
FileUtils.mkdir_p(results_dir) if defined?(FileUtils)
require 'fileutils'
FileUtils.mkdir_p(results_dir)

results_file = File.join(results_dir, 'exp5_vosk_librispeech.txt')
File.open(results_file, 'w') do |f|
  f.puts "Experiment 5: Vosk Pre-trained Model — LibriSpeech dev-clean"
  f.puts "Model: #{File.basename(model_path)}"
  f.puts "Date: #{Time.now.strftime('%Y-%m-%d %H:%M')}"
  f.puts "Overall WER: #{overall_wer}%"
  f.puts "Total errors: #{total_errors} / #{total_ref_words}"
  f.puts "Decode time: #{decode_time}s"
  f.puts ""
  f.puts "#{'=' * 120}"
  f.puts "%-4s  %-18s  %-6s  %s" % ['#', 'ID', 'WER', 'REF / HYP']
  f.puts "#{'=' * 120}"
  per_utt_results.each_with_index do |r, i|
    f.puts "%-4d  %-18s  %-6s  REF: %s" % [i + 1, r[:id], "#{r[:wer]}%", r[:ref]]
    f.puts "%-4s  %-18s  %-6s  HYP: %s" % ['', '', '', r[:hyp]]
  end
end
puts "\n  Results saved to #{results_file}"

model.free
puts "=" * 78
