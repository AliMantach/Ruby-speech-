#!/usr/bin/env ruby
# frozen_string_literal: true
$stdout.sync = true

# ============================================================================
# Live Microphone ASR — Vosk + Custom 4-gram LM Rescoring
# ============================================================================
# Two-pass real-time speech recognition:
#   Pass 1: Vosk DNN-HMM decodes audio → N-best hypotheses
#   Pass 2: Custom 4-gram Kneser-Ney LM rescores → best output
#
# Pipeline:
#   MIC → ffmpeg (16kHz PCM) → Vosk DNN-HMM → N-best → LM rescore → TEXT
#
# Usage:
#   ruby bin/recognize_vosk_mic.rb                  # live mic (continuous)
#   ruby bin/recognize_vosk_mic.rb --no-rescore     # Vosk only (no LM)
#   ruby bin/recognize_vosk_mic.rb --chunk=3        # 3-second chunks
#   ruby bin/recognize_vosk_mic.rb --nbest=20       # 20-best rescoring
# ============================================================================

$LOAD_PATH.unshift(File.join(File.dirname(__FILE__), '..', 'lib'))
require 'ruby_speech'
require_relative '../lib/vosk/vosk_ffi'
require_relative '../lib/language_model/ngram'

# ── Parameters ────────────────────────────────────────────────────────────
CHUNK_SECS  = 5           # seconds per recording chunk
N_BEST      = 10          # N-best hypotheses for rescoring
LM_WEIGHT   = 0.8         # weight for LM score
MIC_NAME    = "Microphone Array (Realtek(R) Audio)"
SAMPLE_RATE = 16000

use_rescore = true
chunk_secs  = CHUNK_SECS
n_best      = N_BEST

ARGV.each do |arg|
  case arg
  when '--no-rescore'      then use_rescore = false
  when /^--chunk=(.+)/     then chunk_secs = $1.to_f
  when /^--nbest=(\d+)/    then n_best = $1.to_i
  when '--help', '-h'
    puts "Usage: ruby bin/recognize_vosk_mic.rb [--no-rescore] [--chunk=5] [--nbest=10]"
    exit 0
  end
end

# ── LM scoring function ──────────────────────────────────────────────────
def score_with_lm(lm, text)
  words = text.strip.split
  return -100.0 if words.empty?

  total_log_prob = 0.0
  words.each_with_index do |word, i|
    context_start = [0, i - lm.order + 1].max
    context = words[context_start...i]
    log_p = lm.log_prob(word.downcase, context.map(&:downcase))
    total_log_prob += log_p
  end
  total_log_prob / words.length
end

def rescore_alternatives(lm, alternatives)
  scored = alternatives.map do |alt|
    lm_score = score_with_lm(lm, alt[:text])
    vosk_score = alt[:confidence]
    combined = (1.0 - LM_WEIGHT) * vosk_score + LM_WEIGHT * lm_score
    alt.merge(lm_score: lm_score, combined: combined)
  end
  scored.max_by { |a| a[:combined] }
end

# ============================================================================
# MAIN
# ============================================================================
puts "=" * 70
puts "  Live Microphone ASR — Vosk + Custom LM"
puts "=" * 70
puts "  Mic: #{MIC_NAME}"
puts "  Chunk: #{chunk_secs}s | Rescore: #{use_rescore ? "#{n_best}-best + 4-gram LM" : 'OFF'}"
puts "=" * 70

# ── Load Vosk model ──────────────────────────────────────────────────────
model_path = File.expand_path('../models/vosk/vosk-model-small-en-us-0.15', __dir__)
unless File.directory?(model_path)
  puts "  ERROR: Vosk model not found at #{model_path}"
  exit 1
end

Vosk.set_log_level(-1)

puts "\n  [1/2] Loading Vosk acoustic model..."
t0 = Process.clock_gettime(Process::CLOCK_MONOTONIC)
vosk_model = Vosk::Model.new(model_path)
t1 = Process.clock_gettime(Process::CLOCK_MONOTONIC)
puts "        Loaded in #{(t1 - t0).round(1)}s"

# ── Load custom LM (optional) ────────────────────────────────────────────
lm = nil
if use_rescore
  lm_bin = File.expand_path('../models/trained/language/ngram.bin.lm', __dir__)
  lm_json = File.expand_path('../models/trained/language/ngram.lm', __dir__)

  if File.exist?(lm_bin)
    puts "  [2/2] Loading custom 4-gram LM (binary)..."
    t0 = Process.clock_gettime(Process::CLOCK_MONOTONIC)
    lm = RubySpeech::LanguageModel::NGram.load_binary(lm_bin)
    t1 = Process.clock_gettime(Process::CLOCK_MONOTONIC)
    puts "        Loaded in #{(t1 - t0).round(1)}s: #{lm.order}-gram, #{lm.vocab_size} vocab"
  elsif File.exist?(lm_json)
    puts "  [2/2] Loading custom 4-gram LM (JSON)..."
    t0 = Process.clock_gettime(Process::CLOCK_MONOTONIC)
    lm = RubySpeech::LanguageModel::NGram.load(lm_json)
    t1 = Process.clock_gettime(Process::CLOCK_MONOTONIC)
    puts "        Loaded in #{(t1 - t0).round(1)}s: #{lm.order}-gram, #{lm.vocab_size} vocab"
  else
    puts "  [2/2] No LM found — running without rescoring"
    use_rescore = false
  end
else
  puts "  [2/2] LM rescoring disabled"
end

# ── Live recognition loop ────────────────────────────────────────────────
puts ""
puts "=" * 70
puts "  READY — Speak into your microphone!"
puts "  Recording #{chunk_secs}-second chunks. Press Ctrl+C to stop."
puts "=" * 70
puts ""

null_dev = RUBY_PLATFORM =~ /mingw|mswin|cygwin/ ? 'NUL' : '/dev/null'
chunk_num = 0

loop do
  begin
    chunk_num += 1
    print "  [#{chunk_num}] Listening (#{chunk_secs}s)... "

    # Record audio from microphone using ffmpeg + dshow
    num_samples = (SAMPLE_RATE * chunk_secs).to_i
    bytes_needed = num_samples * 2  # 16-bit = 2 bytes per sample

    cmd = "ffmpeg -y -f dshow -i audio=\"#{MIC_NAME}\" " \
          "-ar #{SAMPLE_RATE} -ac 1 -f s16le -acodec pcm_s16le " \
          "-t #{chunk_secs} pipe:1 2>#{null_dev}"

    pcm_data = IO.popen(cmd, 'rb') { |io| io.read }

    if pcm_data.nil? || pcm_data.bytesize < 1000
      puts "No audio captured. Check microphone."
      next
    end

    # Create Vosk recognizer for this chunk
    rec = Vosk::Recognizer.new(vosk_model, sample_rate: SAMPLE_RATE.to_f)
    rec.set_max_alternatives(n_best) if use_rescore

    # Feed audio to Vosk
    chunk_size = 4000
    offset = 0
    while offset < pcm_data.bytesize
      chunk = pcm_data.byteslice(offset, chunk_size)
      rec.accept_waveform(chunk)
      offset += chunk_size
    end

    result = rec.final_result
    rec.free

    # Extract text
    if use_rescore && result['alternatives']
      alternatives = result['alternatives'].map do |alt|
        { text: alt['text'] || '', confidence: alt['confidence'] || 0.0 }
      end.reject { |a| a[:text].strip.empty? }

      if alternatives.any?
        best = rescore_alternatives(lm, alternatives)
        vosk_1best = alternatives.first[:text]
        text = best[:text]

        if text == vosk_1best
          puts "\"#{text}\""
        else
          puts "\"#{text}\"  (Vosk: \"#{vosk_1best}\" → LM rescored)"
        end
      else
        puts "(silence)"
      end
    else
      text = result['text'] || ''
      if text.strip.empty?
        puts "(silence)"
      else
        puts "\"#{text}\""
      end
    end

  rescue Interrupt
    puts "\n\n  Stopped. Goodbye!"
    break
  rescue => e
    puts "\n  Error: #{e.message}"
  end
end

vosk_model.free
