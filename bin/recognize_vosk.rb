#!/usr/bin/env ruby
# frozen_string_literal: true
$stdout.sync = true

# ============================================================================
# Vosk Speech Recognition — Single File or Microphone
# ============================================================================
# Uses a pre-trained Vosk/Kaldi model for high-accuracy ASR.
# Zero gem dependencies (uses Ruby Fiddle for FFI).
#
# Usage:
#   ruby bin/recognize_vosk.rb --file=audio.wav
#   ruby bin/recognize_vosk.rb --file=audio.flac --ref="expected text"
#   ruby bin/recognize_vosk.rb --file=audio.wav --words    # show word timestamps
# ============================================================================

$LOAD_PATH.unshift(File.join(File.dirname(__FILE__), '..', 'lib'))
require_relative '../lib/vosk/vosk_ffi'

# ── Parse arguments ──────────────────────────────────────────────────────
file_path = nil
ref_text  = nil
show_words = false
model_path = nil

ARGV.each do |arg|
  case arg
  when /^--file=(.+)/    then file_path  = $1
  when /^--ref=(.+)/     then ref_text   = $1
  when /^--model=(.+)/   then model_path = $1
  when '--words'         then show_words = true
  when '--help', '-h'
    puts "Usage: ruby bin/recognize_vosk.rb --file=AUDIO [--ref=TEXT] [--words] [--model=PATH]"
    exit 0
  end
end

unless file_path
  puts "ERROR: --file=AUDIO required"
  puts "Usage: ruby bin/recognize_vosk.rb --file=AUDIO [--ref=TEXT] [--words]"
  exit 1
end

unless File.exist?(file_path)
  puts "ERROR: File not found: #{file_path}"
  exit 1
end

# ── Default model path ───────────────────────────────────────────────────
model_path ||= File.expand_path('../models/vosk/vosk-model-small-en-us-0.15', __dir__)
unless File.directory?(model_path)
  puts "ERROR: Vosk model not found at #{model_path}"
  puts "Download from: https://alphacephei.com/vosk/models"
  exit 1
end

# ── WER computation ──────────────────────────────────────────────────────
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

# ── Recognize ────────────────────────────────────────────────────────────
puts "=" * 70
puts "  Vosk Speech Recognition"
puts "=" * 70
puts "  Model: #{File.basename(model_path)}"
puts "  Audio: #{file_path}"
puts ""

Vosk.set_log_level(-1)  # suppress Kaldi logs

puts "  Loading model..."
t0 = Process.clock_gettime(Process::CLOCK_MONOTONIC)
model = Vosk::Model.new(model_path)
t1 = Process.clock_gettime(Process::CLOCK_MONOTONIC)
puts "  Model loaded in #{(t1 - t0).round(1)}s"

puts "  Decoding audio..."
t0 = Process.clock_gettime(Process::CLOCK_MONOTONIC)
result = Vosk.recognize_file(model, file_path, words: show_words)
t1 = Process.clock_gettime(Process::CLOCK_MONOTONIC)

hyp_text = result['text'] || ''
puts ""
puts "  Result: #{hyp_text}"
puts "  Time:   #{(t1 - t0).round(2)}s"

if show_words && result['result']
  puts ""
  puts "  Word timestamps:"
  result['result'].each do |w|
    puts "    [#{w['start'].round(2)}s - #{w['end'].round(2)}s] #{w['word']}"
  end
end

if ref_text
  puts ""
  ref_words = ref_text.split
  hyp_words = hyp_text.split
  wer = compute_wer(ref_words, hyp_words)
  puts "  Reference:  #{ref_text}"
  puts "  Hypothesis: #{hyp_text}"
  puts "  WER: #{wer[:wer]}% (#{wer[:errors]}/#{wer[:ref_len]} words)"
end

model.free
puts ""
puts "=" * 70
