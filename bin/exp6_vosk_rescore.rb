#!/usr/bin/env ruby
# frozen_string_literal: true
$stdout.sync = true

# ============================================================================
# Experiment 6: Vosk + Custom LM Rescoring
# ============================================================================
# Two-pass ASR system:
#   Pass 1: Vosk pre-trained DNN-HMM generates N-best hypotheses
#   Pass 2: Our custom 4-gram Kneser-Ney LM rescores to pick the best
#
# This demonstrates how our trained language model can improve ASR output
# from a pre-trained acoustic model.
#
# Usage:
#   ruby bin/exp6_vosk_rescore.rb
#   ruby bin/exp6_vosk_rescore.rb --max=100
#   ruby bin/exp6_vosk_rescore.rb --nbest=20
# ============================================================================

$LOAD_PATH.unshift(File.join(File.dirname(__FILE__), '..', 'lib'))
require 'ruby_speech'
require_relative '../lib/vosk/vosk_ffi'
require_relative '../lib/dataset_loaders/librispeech_loader'
require_relative '../lib/language_model/ngram'
require 'fileutils'

# ── Parameters ────────────────────────────────────────────────────────────
MAX_TEST   = 50
N_BEST     = 10          # number of hypotheses from Vosk
LM_WEIGHT  = 0.8         # weight for LM score in rescoring (vs Vosk confidence)
MODEL_NAME = 'vosk-model-small-en-us-0.15'

# Parse args
model_path = nil
ARGV.each do |arg|
  case arg
  when /^--max=(\d+)/    then MAX_TEST = $1.to_i
  when /^--nbest=(\d+)/  then N_BEST   = $1.to_i
  when /^--lmw=(.+)/     then LM_WEIGHT = $1.to_f
  when /^--model=(.+)/   then model_path = $1
  end
end

model_path ||= File.expand_path("../models/vosk/#{MODEL_NAME}", __dir__)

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

# ── LM scoring ───────────────────────────────────────────────────────────
def score_with_lm(lm, text)
  words = text.strip.split
  return -100.0 if words.empty?

  # Score the sentence with our n-gram LM
  total_log_prob = 0.0
  n = [lm.order, words.length].min

  words.each_with_index do |word, i|
    context_start = [0, i - lm.order + 1].max
    context = words[context_start...i]
    log_p = lm.log_prob(word.downcase, context.map(&:downcase))
    total_log_prob += log_p
  end

  # Normalize by sentence length to avoid bias toward shorter sentences
  total_log_prob / words.length
end

# ============================================================================
# MAIN
# ============================================================================
puts "=" * 78
puts "  Experiment 6: Vosk + Custom 4-gram LM Rescoring"
puts "  Pass 1: Vosk DNN-HMM → #{N_BEST}-best hypotheses"
puts "  Pass 2: 4-gram Kneser-Ney LM rescoring"
puts "  LM weight: #{LM_WEIGHT}"
puts "  Test: #{MAX_TEST} utterances"
puts "=" * 78

# ── Load Vosk model ──────────────────────────────────────────────────────
unless File.directory?(model_path)
  puts "  ERROR: Vosk model not found at #{model_path}"
  exit 1
end

Vosk.set_log_level(-1)

puts "\n  Loading Vosk acoustic model..."
t0 = Process.clock_gettime(Process::CLOCK_MONOTONIC)
vosk_model = Vosk::Model.new(model_path)
t1 = Process.clock_gettime(Process::CLOCK_MONOTONIC)
puts "  Vosk model loaded in #{(t1 - t0).round(1)}s"

# ── Load our custom LM ──────────────────────────────────────────────────
lm_bin = File.expand_path('../models/trained/language/ngram.bin.lm', __dir__)
lm_json = File.expand_path('../models/trained/language/ngram.lm', __dir__)

if File.exist?(lm_bin)
  puts "\n  Loading custom 4-gram LM (binary)..."
  t0 = Process.clock_gettime(Process::CLOCK_MONOTONIC)
  lm = RubySpeech::LanguageModel::NGram.load_binary(lm_bin)
  t1 = Process.clock_gettime(Process::CLOCK_MONOTONIC)
  puts "  LM loaded in #{(t1 - t0).round(1)}s: #{lm.order}-gram, #{lm.vocab_size} vocab"
elsif File.exist?(lm_json)
  puts "\n  Loading custom 4-gram LM (JSON)..."
  t0 = Process.clock_gettime(Process::CLOCK_MONOTONIC)
  lm = RubySpeech::LanguageModel::NGram.load(lm_json)
  t1 = Process.clock_gettime(Process::CLOCK_MONOTONIC)
  puts "  LM loaded in #{(t1 - t0).round(1)}s: #{lm.order}-gram, #{lm.vocab_size} vocab"
else
  puts "  ERROR: No language model found!"
  puts "  Expected: #{lm_bin} or #{lm_json}"
  exit 1
end

# ── Load test data ───────────────────────────────────────────────────────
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
puts "  Test: #{test.size} utterances"

# ── Decode + Rescore ─────────────────────────────────────────────────────
puts "\n  Decoding #{test.size} utterances (Vosk #{N_BEST}-best + LM rescore)..."
puts "  #{'=' * 130}"
puts "  %-4s  %-18s  %-35s  %-35s  %-35s  %s" % ['#', 'ID', 'REFERENCE', 'VOSK 1-BEST', 'RESCORED', 'WER']
puts "  #{'=' * 130}"

# Track results for all 3 systems
vosk_total_errors = 0
rescore_total_errors = 0
total_ref_words = 0
improved = 0
degraded = 0
unchanged = 0

t0 = Process.clock_gettime(Process::CLOCK_MONOTONIC)

test.each_with_index do |utt, idx|
  ref_text  = utt[:transcript]
  ref_words = ref_text.split

  # Pass 1: Get N-best from Vosk
  begin
    result = Vosk.recognize_file(vosk_model, utt[:path], n_best: N_BEST)
  rescue => e
    puts "  %-4d  %-18s  ERROR: #{e.message}" % [idx + 1, utt[:id]]
    next
  end

  # Extract alternatives
  alternatives = result['alternatives'] || [result]
  alternatives = alternatives.map do |alt|
    text = alt['text'] || ''
    confidence = alt['confidence'] || 0.0
    { text: text, confidence: confidence }
  end.reject { |a| a[:text].strip.empty? }

  if alternatives.empty?
    puts "  %-4d  %-18s  (no output)" % [idx + 1, utt[:id]]
    next
  end

  # Vosk 1-best (no rescoring)
  vosk_best = alternatives.first[:text]

  # Pass 2: Rescore with our LM
  scored = alternatives.map do |alt|
    lm_score = score_with_lm(lm, alt[:text])
    vosk_score = alt[:confidence]
    # Combined score: weighted sum of Vosk confidence and LM score
    combined = (1.0 - LM_WEIGHT) * vosk_score + LM_WEIGHT * lm_score
    alt.merge(lm_score: lm_score, combined: combined)
  end

  # Pick best by combined score
  rescored_best = scored.max_by { |a| a[:combined] }[:text]

  # Compute WER for both
  vosk_wer    = compute_wer(ref_words, vosk_best.split)
  rescore_wer = compute_wer(ref_words, rescored_best.split)

  vosk_total_errors    += vosk_wer[:errors]
  rescore_total_errors += rescore_wer[:errors]
  total_ref_words      += vosk_wer[:ref_len]

  if rescore_wer[:wer] < vosk_wer[:wer]
    improved += 1
    marker = '+'
  elsif rescore_wer[:wer] > vosk_wer[:wer]
    degraded += 1
    marker = '-'
  else
    unchanged += 1
    marker = '='
  end

  ref_d = ref_text.length > 33 ? ref_text[0..30] + '...' : ref_text
  v_d   = vosk_best.length > 33 ? vosk_best[0..30] + '...' : vosk_best
  r_d   = rescored_best.length > 33 ? rescored_best[0..30] + '...' : rescored_best

  puts "  %-4d  %-18s  %-35s  %-35s  %-35s  %s %d%%→%d%%" % [
    idx + 1, utt[:id], ref_d, v_d, r_d,
    marker, vosk_wer[:wer], rescore_wer[:wer]
  ]
end

t1 = Process.clock_gettime(Process::CLOCK_MONOTONIC)
decode_time = (t1 - t0).round(1)

puts "  #{'=' * 130}"

# ── Results ──────────────────────────────────────────────────────────────
vosk_wer_overall    = total_ref_words > 0 ? (vosk_total_errors.to_f / total_ref_words * 100).round(1) : 0.0
rescore_wer_overall = total_ref_words > 0 ? (rescore_total_errors.to_f / total_ref_words * 100).round(1) : 0.0
improvement = (vosk_wer_overall - rescore_wer_overall).round(1)

puts ""
puts "  +====================================================================+"
puts "  |  RESULTS — Vosk + Custom LM Rescoring                             |"
puts "  +====================================================================+"
puts "  |  System                   WER       Accuracy                       |"
puts "  |  ─────────────────────────────────────────────────────             |"
puts "  |  Exp4: Custom GMM-HMM    98.5%%      1.5%%                          |"
puts "  |  Exp5: Vosk 1-best       %-6s    %-6s                        |" % ["#{vosk_wer_overall}%", "#{(100 - vosk_wer_overall).round(1)}%"]
puts "  |  Exp6: Vosk + Our LM     %-6s    %-6s                        |" % ["#{rescore_wer_overall}%", "#{(100 - rescore_wer_overall).round(1)}%"]
puts "  +--------------------------------------------------------------------+"
puts "  |  LM Rescoring Effect:                                              |"
puts "  |  WER change: %+.1f%% (%s)%s|" % [
  -improvement,
  improvement > 0 ? 'IMPROVED' : improvement < 0 ? 'DEGRADED' : 'NO CHANGE',
  ' ' * [1, 38 - improvement.to_s.length].max
]
puts "  |  Improved: %-4d | Degraded: %-4d | Unchanged: %-4d              |" % [improved, degraded, unchanged]
puts "  +--------------------------------------------------------------------+"
puts "  |  Config: #{N_BEST}-best, LM weight=#{LM_WEIGHT}, #{lm.order}-gram #{lm.vocab_size} vocab#{' ' * [1, 25 - lm.vocab_size.to_s.length].max}|"
puts "  |  Time: #{decode_time}s (#{(decode_time / test.size).round(2)}s/utt)#{' ' * [1, 40 - decode_time.to_s.length].max}|"
puts "  +====================================================================+"

# ── Save results ─────────────────────────────────────────────────────────
results_dir = File.expand_path('../results', __dir__)
FileUtils.mkdir_p(results_dir)
results_file = File.join(results_dir, 'exp6_vosk_rescore.txt')
File.open(results_file, 'w') do |f|
  f.puts "Experiment 6: Vosk + Custom 4-gram LM Rescoring"
  f.puts "Date: #{Time.now.strftime('%Y-%m-%d %H:%M')}"
  f.puts "Vosk model: #{File.basename(model_path)}"
  f.puts "LM: #{lm.order}-gram, #{lm.vocab_size} vocab"
  f.puts "N-best: #{N_BEST}, LM weight: #{LM_WEIGHT}"
  f.puts ""
  f.puts "Vosk 1-best WER: #{vosk_wer_overall}%"
  f.puts "Rescored WER:    #{rescore_wer_overall}%"
  f.puts "Improvement:     #{improvement}%"
  f.puts "Improved/Degraded/Unchanged: #{improved}/#{degraded}/#{unchanged}"
end
puts "\n  Results saved to #{results_file}"

vosk_model.free
puts "=" * 78
