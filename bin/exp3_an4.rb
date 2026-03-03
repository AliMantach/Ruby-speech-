#!/usr/bin/env ruby
# frozen_string_literal: true
$stdout.sync = true

# ============================================================================
# Experiment 3: AN4 Connected Speech Recognition
# ============================================================================
# Dataset: CMU AN4 Alphanumeric (~948 train, ~130 test, ~130-word vocab)
# Optimal config: 4 Gaussians, 15 iterations, per-utterance CMVN
# Expected: ~83.1% ranking accuracy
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
require_relative '../lib/dataset_loaders/an4_loader'
require_relative '../lib/acoustic_model/trainer'
require_relative '../lib/acoustic_model/hmm'

# ── Optimal parameters ────────────────────────────────────────────────────
NUM_GAUSSIANS  = 4
NUM_ITERATIONS = 15
MIN_VARIANCE   = 0.001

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
puts "  Experiment 3: AN4 Connected Speech Recognition"
puts "  Gaussians: #{NUM_GAUSSIANS} | Iterations: #{NUM_ITERATIONS}"
puts "  CMVN: per-utterance | Native: #{defined?(RUBY_SPEECH_NATIVE) && RUBY_SPEECH_NATIVE}"
puts "=" * 70

# ── Load dataset ──────────────────────────────────────────────────────────
loader = RubySpeech::DatasetLoaders::AN4Loader.new('data/audio/an4')
train, test = loader.load

puts "\n  Train: #{train.size} | Test: #{test.size}"
puts "  Dictionary: #{loader.dictionary.size} words"
puts "  Phones: #{loader.phone_list.size}"

# ── Extract features ─────────────────────────────────────────────────────
puts "  Extracting MFCC features (per-utterance CMVN)..."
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

model_dir = 'models/trained/an4'
trainer.save_model(model_dir)

# ── Test: Score each utterance against ALL test transcriptions ────────────
# For each test utterance, score every unique transcription's phone sequence
# and pick the highest-scoring one as HYP. Show REF vs HYP.
puts "\n  Testing (#{test.size} utterances — closed-set recognition)..."

# Build candidate pool: all unique (transcript, phone_seq) from test set
candidates = []
seen = {}
test.each do |utt|
  key = utt[:words].join(' ')
  next if seen[key]
  seen[key] = true
  candidates << { transcript: key, phones: utt[:phones] }
end
puts "  Candidate transcriptions: #{candidates.size}"

puts "  #{'─' * 90}"
puts "  %-5s  %-15s  %-28s  %-28s  %s" % ['#', 'ID', 'REF', 'HYP', 'Result']
puts "  #{'─' * 90}"

n_correct = 0
n_total = 0

test.each_with_index do |utt, idx|
  features = utt[:features]
  ref_phones = utt[:phones]
  next if features.nil? || ref_phones.nil? || ref_phones.empty?

  ref_text = utt[:words].join(' ')

  # Score all candidates
  best_hyp = nil
  best_score = -Float::INFINITY
  candidates.each do |cand|
    score = viterbi_score(features, ['SIL'] + cand[:phones] + ['SIL'], phone_hmms)
    if score > best_score
      best_score = score
      best_hyp = cand[:transcript]
    end
  end

  ok = (best_hyp == ref_text)
  n_correct += 1 if ok
  n_total += 1

  mark = ok ? 'OK' : 'MISS'
  ref_disp = ref_text.length > 26 ? ref_text[0..23] + '...' : ref_text
  hyp_disp = best_hyp ? (best_hyp.length > 26 ? best_hyp[0..23] + '...' : best_hyp) : '???'
  puts "  %-5d  %-15s  %-28s  %-28s  %s" % [idx + 1, utt[:id], ref_disp, hyp_disp, mark]
end

# ── Results ──────────────────────────────────────────────────────────────
acc = n_total > 0 ? (n_correct.to_f / n_total * 100).round(1) : 0

puts "  #{'─' * 90}"
puts "\n  RESULTS: #{n_correct}/#{n_total} = #{acc}% accuracy"
puts "  (Closed-set: each utterance scored against #{candidates.size} candidate transcriptions)"
puts "  Training time: #{train_time}s"
puts "  Model: #{NUM_GAUSSIANS}G × #{phone_list.size} phones × 3 states = #{NUM_GAUSSIANS * phone_list.size * 3 * (1 + 39 + 39)} parameters"
puts "=" * 70
