#!/usr/bin/env ruby
# frozen_string_literal: true
$stdout.sync = true

# ============================================================================
# Experiment 1: FSDD Single-Speaker Digit Recognition
# ============================================================================
# Dataset: Free Spoken Digit Dataset — 1 speaker ("george"), 10 digits
# Optimal config: 4 Gaussians, 15 iterations, per-utterance CMVN
# Expected: 100% accuracy, 0% WER
# ============================================================================

$LOAD_PATH.unshift(File.join(File.dirname(__FILE__), '..', 'lib'))

begin
  ext_dir = File.expand_path('../ext/ruby_speech_native', __dir__)
  $LOAD_PATH.unshift(ext_dir) unless $LOAD_PATH.include?(ext_dir)
  require 'ruby_speech_native'
  RUBY_SPEECH_NATIVE = true
rescue LoadError
  RUBY_SPEECH_NATIVE = false
end

require 'ruby_speech'
require_relative '../lib/dataset_loaders/fsdd_loader'
require_relative '../lib/acoustic_model/trainer'
require_relative '../lib/acoustic_model/hmm'

# ── Optimal parameters ────────────────────────────────────────────────────
NUM_GAUSSIANS  = 4
NUM_ITERATIONS = 15
MIN_VARIANCE   = 0.001
PHONE_BONUS    = 0.3
SPEAKER        = 'george'

# ── MFCC extraction (per-utterance CMVN — default) ───────────────────────
def extract_mfcc(wav_path)
  raw_dir = File.join(File.dirname(wav_path), '.raw16k')
  Dir.mkdir(raw_dir) unless File.exist?(raw_dir)
  raw_path = File.join(raw_dir, File.basename(wav_path, '.*') + '.raw')

  unless File.exist?(raw_path)
    src = wav_path.tr('\\', '/')
    dst = raw_path.tr('\\', '/')
    system("ffmpeg -y -i \"#{src}\" -ar 16000 -ac 1 -f s16le -acodec pcm_s16le \"#{dst}\" 2>NUL")
  end
  return nil unless File.exist?(raw_path) && File.size(raw_path) > 0

  raw = File.binread(raw_path)
  samples = raw.unpack('s*').map { |s| s / 32768.0 }
  return nil if samples.length < 400

  RubySpeech::Features::MFCC.new.extract(samples)
end

# ── Viterbi scoring ──────────────────────────────────────────────────────
def viterbi_score(features, phones, phone_hmms)
  num_frames = features.length
  spp = 3
  num_states = phones.length * spp
  return -Float::INFINITY if num_states == 0 || num_frames < num_states

  states = []
  phones.each do |ph|
    hmm = phone_hmms[ph]
    return -Float::INFINITY unless hmm
    spp.times { |s| states << [hmm, s] }
  end

  prev = Array.new(num_states, -Float::INFINITY)
  prev[0] = states[0][0].gmms[states[0][1]].log_likelihood(features[0])

  (1...num_frames).each do |t|
    curr = Array.new(num_states, -Float::INFINITY)
    num_states.times do |s|
      hmm, si = states[s]
      emit = hmm.gmms[si].log_likelihood(features[t])
      curr[s] = prev[s] + hmm.log_transitions[si][si] + emit
      if s > 0
        prev_hmm = states[s - 1][0]
        fwd_trans = (prev_hmm == hmm) ? hmm.log_transitions[si - 1][si] : prev_hmm.log_transitions[spp - 1][spp]
        score_fwd = prev[s - 1] + fwd_trans + emit
        curr[s] = score_fwd if score_fwd >= curr[s]
      end
    end
    prev = curr
  end

  last_start = (phones.length - 1) * spp
  best = -Float::INFINITY
  spp.times { |s| best = prev[last_start + s] if prev[last_start + s] > best }
  best / num_frames
end

# ============================================================================
# MAIN
# ============================================================================
puts "=" * 70
puts "  Experiment 1: FSDD Single-Speaker Digit Recognition"
puts "  Speaker: #{SPEAKER} | Gaussians: #{NUM_GAUSSIANS} | Iterations: #{NUM_ITERATIONS}"
puts "  CMVN: per-utterance | Native: #{defined?(RUBY_SPEECH_NATIVE) && RUBY_SPEECH_NATIVE}"
puts "=" * 70

# ── Load dataset ──────────────────────────────────────────────────────────
loader = RubySpeech::DatasetLoaders::FSDDLoader.new('data/audio/fsdd')
loader.load(speakers: [SPEAKER], max: 0)
train, test = loader.split_train_test

puts "\n  Train: #{train.size} | Test: #{test.size}"

# ── Extract features ─────────────────────────────────────────────────────
puts "  Extracting MFCC features..."
t0 = Process.clock_gettime(Process::CLOCK_MONOTONIC)
(train + test).each { |utt| utt[:features] = extract_mfcc(utt[:path]) }
train.reject! { |u| u[:features].nil? || u[:features].empty? }
test.reject!  { |u| u[:features].nil? || u[:features].empty? }
t1 = Process.clock_gettime(Process::CLOCK_MONOTONIC)
puts "  Done: #{train.size + test.size} utterances in #{(t1 - t0).round(1)}s"

# ── Train ────────────────────────────────────────────────────────────────
phone_list = loader.phone_list
phone_list << 'SIL' unless phone_list.include?('SIL')

schedule = []
g = 1; steps = []
while g <= NUM_GAUSSIANS; steps << g; g *= 2; end
ips = [NUM_ITERATIONS / steps.size, 2].max
total_iters = ips * steps.size
steps.each_with_index { |gs, i| schedule << { iteration: i * ips + 1, gaussians: gs } }

config = {
  num_iterations: total_iters,
  num_states_per_phone: 3,
  num_gaussians: NUM_GAUSSIANS,
  min_variance: MIN_VARIANCE,
  min_iterations: total_iters,
  num_gaussians_schedule: schedule
}

trainer = RubySpeech::AcousticModel::Trainer.new(phone_list, config, feature_dim: 39)

training_data = train.filter_map do |utt|
  next if utt[:features].nil? || utt[:phones].nil?
  { features: utt[:features], phones: ['SIL'] + utt[:phones] + ['SIL'] }
end

puts "\n  Training (#{training_data.size} utterances, #{NUM_GAUSSIANS}G, #{total_iters} iterations)..."
t0 = Process.clock_gettime(Process::CLOCK_MONOTONIC)
phone_hmms = trainer.train(training_data)
t1 = Process.clock_gettime(Process::CLOCK_MONOTONIC)
train_time = (t1 - t0).round(1)
puts "  Training completed in #{train_time}s"

model_dir = 'models/trained/fsdd_single_speaker'
trainer.save_model(model_dir)

# ── Test with REF vs HYP ────────────────────────────────────────────────
word_phones = RubySpeech::DatasetLoaders::FSDDLoader::DIGIT_PHONES
words = RubySpeech::DatasetLoaders::FSDDLoader::DIGIT_WORDS

puts "\n  Testing (#{test.size} utterances)..."
puts "  #{'─' * 60}"
puts "  %-20s  %-8s  %-8s  %s" % ['ID', 'REF', 'HYP', 'Result']
puts "  #{'─' * 60}"

correct = 0
total = 0
per_digit = Hash.new { |h, k| h[k] = { correct: 0, total: 0 } }

test.each do |utt|
  best_word = nil
  best_score = -Float::INFINITY
  words.each do |w|
    full_phones = ['SIL'] + word_phones[w] + ['SIL']
    s = viterbi_score(utt[:features], full_phones, phone_hmms) + PHONE_BONUS * word_phones[w].length
    if s > best_score
      best_score = s
      best_word = w
    end
  end

  ref = utt[:transcript]
  hyp = best_word
  ok = (ref == hyp)
  correct += 1 if ok
  total += 1
  per_digit[ref][:total] += 1
  per_digit[ref][:correct] += 1 if ok

  mark = ok ? 'OK' : 'MISS'
  puts "  %-20s  %-8s  %-8s  %s" % [utt[:id], ref, hyp, mark]
end

# ── Results ──────────────────────────────────────────────────────────────
acc = (correct.to_f / total * 100).round(1)
wer = (100 - acc).round(1)

puts "  #{'─' * 60}"
puts "\n  RESULTS: #{correct}/#{total} = #{acc}% accuracy (WER: #{wer}%)"
puts "  Training time: #{train_time}s"
puts "  Model: #{NUM_GAUSSIANS}G × #{phone_list.size} phones × 3 states = #{NUM_GAUSSIANS * phone_list.size * 3 * (1 + 39 + 39)} parameters"

puts "\n  Per-digit breakdown:"
per_digit.sort.each do |digit, stats|
  dacc = stats[:total] > 0 ? (stats[:correct].to_f / stats[:total] * 100).round(0) : 0
  puts "    %-8s: %d/%d = %d%%" % [digit, stats[:correct], stats[:total], dacc]
end
puts "=" * 70
