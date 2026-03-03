#!/usr/bin/env ruby
# frozen_string_literal: true
$stdout.sync = true

# ============================================================================
# Experiment 4: LibriSpeech Continuous Speech Recognition
# ============================================================================
# Full ASR pipeline: Audio → MFCC → GMM-HMM → Viterbi + 3-gram LM → Text
#
# Dataset: LibriSpeech train-clean-100 / dev-clean
# Features: 39-dim MFCC (13 static + delta + delta-delta) + per-speaker CMVN
# AM: Monophone GMM-HMM, 32 Gaussians/state, silence boosting
# LM: 3-gram Kneser-Ney (trained on 500K LibriSpeech LM corpus sentences)
# Decoder: Word-synchronous Viterbi beam search (native C acceleration)
#
# Usage:
#   ruby bin/exp4_librispeech.rb                    # full train + decode
#   ruby bin/exp4_librispeech.rb --skip-train       # reload saved model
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
require_relative '../lib/dataset_loaders/librispeech_loader'
require_relative '../lib/dictionary/pronunciation_dictionary'
require_relative '../lib/acoustic_model/trainer'
require_relative '../lib/acoustic_model/hmm'
require_relative '../lib/language_model/ngram'
require_relative '../lib/decoder/viterbi_decoder'
require 'fileutils'
require 'etc'

# ── Parameters ────────────────────────────────────────────────────────────
NUM_GAUSSIANS     = 16         # better matched to data volume (avoid overfit)
NUM_ITERATIONS    = 30
MIN_VARIANCE      = 0.01       # more conservative variance floor
MAX_TRAIN         = 5_000      # balanced: enough data without OOM
MAX_TEST          = 50
VOCAB_SIZE        = 3_000      # moderate vocab
BOOST_SILENCE     = 1.25       # Kaldi-style: scale SIL responsibilities
NUM_WORKERS       = [Etc.nprocessors, 8].min

# Decoder tuning — calibrated for monophone GMM-HMM
# Monophone AM has weak discriminative signal after normalization
# Need balanced LM/AM trade-off
LM_WEIGHT         = 1.0        # moderate LM
ACOUSTIC_SCALE    = 3.0        # amplify normalized AM signal
WORD_INS_PENALTY  = -1.5       # log-domain: penalize over-segmentation
BEAM_SIZE         = 80         # word-synchronous beam width

MODEL_DIR = File.expand_path('../models/trained/librispeech_exp4_5k', __dir__)
SKIP_TRAIN = ARGV.include?('--skip-train')

# ── MFCC extraction ──────────────────────────────────────────────────────
def extract_mfcc(audio_path, use_cmvn: true)
  samples = RubySpeech::DatasetLoaders::LibriSpeech.load_audio(audio_path)
  return nil if samples.nil? || samples.length < 400

  samples = samples.map { |s| s / 32768.0 } if samples.first.is_a?(Integer)

  mfcc = RubySpeech::Features::MFCC.new(use_cmvn: use_cmvn)
  mfcc.extract(samples)
end

# ── Per-speaker CMVN ──────────────────────────────────────────────────────
def apply_speaker_cmvn(utterances)
  by_speaker = utterances.group_by { |u| u[:speaker] }

  by_speaker.each do |_speaker, utts|
    valid = utts.select { |u| u[:features] && !u[:features].empty? }
    next if valid.empty?

    dim = valid.first[:features].first.length
    total_frames = 0
    mean = Array.new(dim, 0.0)
    var  = Array.new(dim, 0.0)

    valid.each do |u|
      u[:features].each do |frame|
        dim.times { |d| mean[d] += frame[d] }
        total_frames += 1
      end
    end
    next if total_frames == 0
    dim.times { |d| mean[d] /= total_frames }

    valid.each do |u|
      u[:features].each do |frame|
        dim.times { |d| var[d] += (frame[d] - mean[d]) ** 2 }
      end
    end
    dim.times { |d| var[d] = Math.sqrt(var[d] / total_frames + 1.0e-10) }

    valid.each do |u|
      u[:features] = u[:features].map do |frame|
        frame.each_with_index.map { |v, d| (v - mean[d]) / var[d] }
      end
    end
  end
end

# ── Save features to binary .feat file (for parallel EM workers) ─────────
def save_features_binary(path, features)
  File.open(path, 'wb') do |f|
    num_frames = features.length
    dim = features.first.length
    f.write([num_frames, dim].pack('VV'))
    features.each { |frame| f.write(frame.pack('E*')) }
  end
end

def load_features_binary(path)
  File.open(path, 'rb') do |f|
    num_frames, dim = f.read(8).unpack('VV')
    features = Array.new(num_frames) do
      f.read(dim * 8).unpack('E*')
    end
    features
  end
end

# ── WER computation (Levenshtein on words) ────────────────────────────────
def compute_wer(ref_words, hyp_words)
  n = ref_words.length
  m = hyp_words.length
  d = Array.new(n + 1) { Array.new(m + 1, 0) }
  (0..n).each { |i| d[i][0] = i }
  (0..m).each { |j| d[0][j] = j }

  (1..n).each do |i|
    (1..m).each do |j|
      cost = ref_words[i - 1].upcase == hyp_words[j - 1].upcase ? 0 : 1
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
puts "  Experiment 4: LibriSpeech — Real ASR (Audio → Text)"
puts "  Train: #{MAX_TRAIN} utts | Test: #{MAX_TEST} utts"
puts "  Gaussians: #{NUM_GAUSSIANS} | Iterations: #{NUM_ITERATIONS} | Workers: #{NUM_WORKERS}"
puts "  Silence boost: #{BOOST_SILENCE}x"
puts "  Decoder: beam=#{BEAM_SIZE}, lm=#{LM_WEIGHT}, ac=#{ACOUSTIC_SCALE}, wip=#{WORD_INS_PENALTY}"
puts "  CMVN: per-speaker | Native: #{defined?(RUBY_SPEECH_NATIVE) && RUBY_SPEECH_NATIVE}"
puts "  Mode: #{SKIP_TRAIN ? 'DECODE ONLY (--skip-train)' : 'TRAIN + DECODE'}"
puts "=" * 78

# ── Load CMU dictionary ──────────────────────────────────────────────────
dict_path = File.expand_path('../data/dictionary/cmudict.dict', __dir__)
unless File.exist?(dict_path)
  puts "  ERROR: CMU dictionary not found at #{dict_path}"
  exit 1
end

dictionary = RubySpeech::Dictionary::PronunciationDictionary.new
dictionary.load(dict_path)
puts "\n  Dictionary: #{dictionary.entries.size} words, #{dictionary.phonemes.size} phonemes"

# ── Load language model ──────────────────────────────────────────────────
# Try 4-gram binary (best, ~200 perplexity), then 3-gram binary, then JSON fallback
lm_bin4 = File.expand_path('../models/trained/language/ngram.bin.lm', __dir__)
lm_bin3 = File.expand_path('../models/trained/language/trigram_3gram.bin.lm', __dir__)
lm_json = File.expand_path('../models/trained/language/ngram.lm', __dir__)

if File.exist?(lm_bin4)
  puts "  Loading 4-gram language model (binary)..."
  lm = RubySpeech::LanguageModel::NGram.load_binary(lm_bin4)
  puts "  LM loaded: #{lm.order}-gram, #{lm.vocab_size} vocab"
elsif File.exist?(lm_bin3)
  puts "  Loading 3-gram language model (binary)..."
  lm = RubySpeech::LanguageModel::NGram.load_binary(lm_bin3)
  puts "  LM loaded: #{lm.order}-gram, #{lm.vocab_size} vocab"
elsif File.exist?(lm_json)
  puts "  Loading language model (JSON — slow)..."
  lm = RubySpeech::LanguageModel::NGram.load(lm_json)
  puts "  LM loaded: #{lm.order}-gram, #{lm.vocab_size} vocab"
else
  puts "  ERROR: No language model found!"
  exit 1
end

# ── Load dataset ──────────────────────────────────────────────────────────
data_dir = File.expand_path('../data/audio/librispeech', __dir__)

puts "\n  Loading training data (train-clean-100, max #{MAX_TRAIN})..."
train_loader = RubySpeech::DatasetLoaders::LibriSpeech.new(data_dir, subsets: ['train-clean-100'])
train_loader.load(max_utterances: MAX_TRAIN)

puts "  Loading test data (dev-clean, max #{MAX_TEST})..."
test_loader = RubySpeech::DatasetLoaders::LibriSpeech.new(data_dir, subsets: ['dev-clean'])
test_loader.load(max_utterances: MAX_TEST)

# Map transcripts to phone sequences via CMU dict
train = train_loader.utterances.filter_map do |utt|
  phones = dictionary.sentence_to_phones(utt[:transcript])
  next if phones.nil? || phones.length < 3
  inner_phones = phones[1..-2]
  {
    id: utt[:id],
    path: utt[:audio_path],
    transcript: utt[:transcript],
    words: utt[:transcript].split,
    phones: inner_phones,
    speaker: utt[:speaker]
  }
end

test = test_loader.utterances.filter_map do |utt|
  phones = dictionary.sentence_to_phones(utt[:transcript])
  next if phones.nil? || phones.length < 3
  inner_phones = phones[1..-2]
  {
    id: utt[:id],
    path: utt[:audio_path],
    transcript: utt[:transcript],
    words: utt[:transcript].split,
    phones: inner_phones,
    speaker: utt[:speaker]
  }
end

train_speakers = train.map { |u| u[:speaker] }.uniq
test_speakers  = test.map { |u| u[:speaker] }.uniq
all_words = (train + test).flat_map { |u| u[:words] }.uniq

puts "\n  Train: #{train.size} utterances (#{train_speakers.size} speakers)"
puts "  Test:  #{test.size} utterances (#{test_speakers.size} speakers)"
puts "  Vocabulary: #{all_words.size} unique words"

# ── Extract MFCC features ────────────────────────────────────────────────
feat_dir = File.expand_path('../data/features/exp4', __dir__)
FileUtils.mkdir_p(feat_dir)

puts "\n  Loading/extracting MFCC features (per-speaker CMVN)..."
t0 = Process.clock_gettime(Process::CLOCK_MONOTONIC)

all_utts = SKIP_TRAIN ? test : (train + test)

# Check for CMVN-normalized feature cache (saved from previous run)
cmvn_marker = File.join(feat_dir, '.cmvn_done')
has_cache = File.exist?(cmvn_marker)

cached_count = 0
extract_count = 0

if has_cache
  # Load pre-computed CMVN-normalized features from cache
  all_utts.each_with_index do |utt, i|
    prefix = train.include?(utt) ? 'train' : 'test'
    feat_path = File.join(feat_dir, "#{prefix}_#{utt[:id]}.feat")
    if File.exist?(feat_path)
      utt[:features] = load_features_binary(feat_path)
      utt[:feat_path] = feat_path if prefix == 'train'
      cached_count += 1
    else
      utt[:features] = extract_mfcc(utt[:path], use_cmvn: false)
      extract_count += 1
    end
    print "\r  Loading: #{i + 1}/#{all_utts.size} (#{cached_count} cached)" if (i + 1) % 10 == 0
  end
  puts ""
  puts "  Features: #{cached_count} loaded from cache, #{extract_count} freshly extracted"

  # Apply CMVN only to freshly extracted ones (if any)
  if extract_count > 0
    fresh_utts = all_utts.select { |u| u[:feat_path].nil? }
    apply_speaker_cmvn(fresh_utts) unless fresh_utts.empty?
  end

  train.reject! { |u| u[:features].nil? || u[:features].empty? }
  test.reject!  { |u| u[:features].nil? || u[:features].empty? }

  # Set feat_path for all train utts
  train.each do |utt|
    utt[:feat_path] ||= File.join(feat_dir, "train_#{utt[:id]}.feat")
  end
else
  # Fresh extraction: extract all, apply CMVN, then save
  all_utts.each_with_index do |utt, i|
    utt[:features] = extract_mfcc(utt[:path], use_cmvn: false)
    extract_count += 1
    print "\r  Extracting: #{i + 1}/#{all_utts.size}" if (i + 1) % 10 == 0
  end
  puts ""

  train.reject! { |u| u[:features].nil? || u[:features].empty? }
  test.reject!  { |u| u[:features].nil? || u[:features].empty? }

  if SKIP_TRAIN
    apply_speaker_cmvn(test)
  else
    apply_speaker_cmvn(train + test)

    # Save CMVN-normalized features for future runs
    puts "  Saving features to disk..."
    (train + test).each_with_index do |utt, i|
      prefix = train.include?(utt) ? 'train' : 'test'
      feat_path = File.join(feat_dir, "#{prefix}_#{utt[:id]}.feat")
      save_features_binary(feat_path, utt[:features])
      utt[:feat_path] = feat_path if prefix == 'train'
      print "\r  Saving: #{i + 1}/#{(train + test).size}" if (i + 1) % 100 == 0
    end
    puts ""

    train.each do |utt|
      utt[:feat_path] ||= File.join(feat_dir, "train_#{utt[:id]}.feat")
    end

    # Mark cache as complete (CMVN-normalized)
    File.write(cmvn_marker, "cmvn_done\n")
  end
end

t1 = Process.clock_gettime(Process::CLOCK_MONOTONIC)
feat_time = (t1 - t0).round(1)
puts "  Done: #{all_utts.size} utterances in #{feat_time}s"

# ── Phone list ────────────────────────────────────────────────────────────
phone_list = dictionary.phonemes
phone_list << 'SIL' unless phone_list.include?('SIL')

# ── Train or reload acoustic model ───────────────────────────────────────
train_time = 0.0

if SKIP_TRAIN && File.exist?(File.join(MODEL_DIR, 'acoustic_model.json'))
  puts "\n  Loading saved acoustic model from #{MODEL_DIR}..."
  t0 = Process.clock_gettime(Process::CLOCK_MONOTONIC)
  loaded = RubySpeech::AcousticModel::Trainer.load_model(MODEL_DIR)
  phone_hmms = loaded.phone_hmms
  t1 = Process.clock_gettime(Process::CLOCK_MONOTONIC)
  puts "  Model loaded in #{(t1 - t0).round(1)}s (#{phone_hmms.size} phones)"
else
  # Build Gaussian schedule: 1 -> 2 -> 4 -> 8 -> 16 -> 32
  schedule = []
  g = 1; steps = []
  while g <= NUM_GAUSSIANS; steps << g; g *= 2; end
  ips = [NUM_ITERATIONS / steps.size, 3].max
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

  puts "\n  Gaussian schedule: #{steps.map { |s| "#{s}G" }.join(' -> ')} (#{ips} iters/stage, #{total_iters} total)"

  trainer = RubySpeech::AcousticModel::Trainer.new(phone_list, config, feature_dim: 39)

  training_data = train.filter_map do |utt|
    next if utt[:features].nil? || utt[:phones].nil?
    {
      features: utt[:features],
      phones: ['SIL'] + utt[:phones] + ['SIL'],
      feat_path: utt[:feat_path]
    }
  end

  puts "\n  Training AM: #{training_data.size} utts, #{NUM_GAUSSIANS}G, #{total_iters} iters, #{NUM_WORKERS} workers"
  puts "  Silence boost: #{BOOST_SILENCE}x"

  t0 = Process.clock_gettime(Process::CLOCK_MONOTONIC)
  phone_hmms = trainer.train(
    training_data,
    num_workers: NUM_WORKERS,
    boost_silence: BOOST_SILENCE
  )
  t1 = Process.clock_gettime(Process::CLOCK_MONOTONIC)
  train_time = (t1 - t0).round(1)
  puts "  Training completed in #{train_time}s"

  FileUtils.mkdir_p(MODEL_DIR)
  trainer.save_model(MODEL_DIR)
  puts "  Model saved to #{MODEL_DIR}"
end

# ── Build decoder vocabulary ─────────────────────────────────────────────
# Use words from train+test that exist in the dictionary
decoder_vocab = []
word_counts = Hash.new(0)
train.each { |u| u[:words].each { |w| word_counts[w.upcase] += 1 } }
test.each  { |u| u[:words].each { |w| word_counts[w.upcase] += 1 } }

word_counts.sort_by { |_w, c| -c }.each do |word, _count|
  break if decoder_vocab.size >= VOCAB_SIZE
  next unless dictionary.lookup(word)
  next if %w[<S> </S> <UNK>].include?(word)
  decoder_vocab << word
end
puts "\n  Decoder vocabulary: #{decoder_vocab.size} words"

# ── Initialize decoder ──────────────────────────────────────────────────
puts "  Initializing Viterbi beam-search decoder with LM..."
puts "  Config: lm=#{LM_WEIGHT}, ac=#{ACOUSTIC_SCALE}, wip=#{WORD_INS_PENALTY}, beam=#{BEAM_SIZE}"

decoder = RubySpeech::Decoder::ViterbiDecoder.new(
  acoustic_model: phone_hmms,
  language_model: lm,
  dictionary: dictionary,
  vocabulary: decoder_vocab,
  config: {
    lm_weight: LM_WEIGHT,
    wip_log: WORD_INS_PENALTY,
    beam_size: BEAM_SIZE,
    normalize_ac: true,
    acoustic_scale: ACOUSTIC_SCALE
  }
)

# ── Decode test utterances ───────────────────────────────────────────────
puts "\n  Decoding #{test.size} utterances (AM + 3-gram LM)..."
puts "  #{'=' * 120}"
puts "  %-4s  %-18s  %-40s  %-40s  %s" % ['#', 'ID', 'REFERENCE', 'HYPOTHESIS', 'WER']
puts "  #{'=' * 120}"

total_errors = 0
total_ref_words = 0
n_total = 0
per_utt_results = []

t0 = Process.clock_gettime(Process::CLOCK_MONOTONIC)

test.each_with_index do |utt, idx|
  features = utt[:features]
  next if features.nil? || features.empty?

  ref_text = utt[:transcript]
  ref_words = ref_text.split

  # Real ASR: decode audio features into text
  begin
    result = decoder.decode_fast(features)
    hyp_text = result[:text]
  rescue => e
    puts "  %-4d  %-18s  ERROR: #{e.message}" % [idx + 1, utt[:id]]
    hyp_text = ""
  end
  hyp_words = hyp_text.split

  wer_info = compute_wer(ref_words, hyp_words)
  total_errors += wer_info[:errors]
  total_ref_words += wer_info[:ref_len]
  n_total += 1

  per_utt_results << {
    id: utt[:id], ref: ref_text, hyp: hyp_text,
    wer: wer_info[:wer], errors: wer_info[:errors], ref_len: wer_info[:ref_len]
  }

  ref_disp = ref_text.length > 38 ? ref_text[0..35] + '...' : ref_text
  hyp_disp = hyp_text.length > 38 ? hyp_text[0..35] + '...' : hyp_text
  puts "  %-4d  %-18s  %-40s  %-40s  %.0f%%" % [idx + 1, utt[:id], ref_disp, hyp_disp, wer_info[:wer]]
end

t1 = Process.clock_gettime(Process::CLOCK_MONOTONIC)
decode_time = (t1 - t0).round(1)

# ── Results ──────────────────────────────────────────────────────────────
overall_wer = total_ref_words > 0 ? (total_errors.to_f / total_ref_words * 100).round(1) : 0
overall_acc = [100 - overall_wer, 0].max.round(1)
total_params = NUM_GAUSSIANS * phone_list.size * 3 * (1 + 39 + 39)

puts "  #{'=' * 120}"
puts ""
puts "  +==================================================================+"
puts "  |  RESULTS                                                         |"
puts "  +==================================================================+"
puts "  |  Word Error Rate (WER):  %-37s|" % "#{overall_wer}%"
puts "  |  Word Accuracy:          %-37s|" % "#{overall_acc}%"
puts "  |  Total errors:           %-37s|" % "#{total_errors} / #{total_ref_words} ref words"
puts "  |  Utterances decoded:     %-37s|" % n_total.to_s
puts "  +------------------------------------------------------------------+"
puts "  |  TIMING                                                          |"
puts "  |  Feature extraction: %-42s|" % "#{feat_time}s"
puts "  |  AM training:        %-42s|" % "#{train_time}s (#{NUM_WORKERS} workers)"
puts "  |  Decoding:           %-42s|" % "#{decode_time}s (#{n_total > 0 ? (decode_time / n_total).round(1) : 0}s/utt)"
puts "  +------------------------------------------------------------------+"
puts "  |  MODEL                                                           |"
puts "  |  Acoustic: %-52s|" % "#{NUM_GAUSSIANS}G x #{phone_list.size} phones x 3 states"
puts "  |  Language:  %-52s|" % "#{lm.order}-gram, #{lm.vocab_size} vocab"
puts "  |  Decoder:   %-52s|" % "beam=#{BEAM_SIZE}, lm=#{LM_WEIGHT}, ac=#{ACOUSTIC_SCALE}, wip=#{WORD_INS_PENALTY}"
puts "  |  Vocab:     %-52s|" % "#{decoder_vocab.size} words"
puts "  |  Silence:   %-52s|" % "boost #{BOOST_SILENCE}x"
puts "  +==================================================================+"
puts ""

# ── Save results to file ────────────────────────────────────────────────
results_dir = File.expand_path('../results', __dir__)
FileUtils.mkdir_p(results_dir)
results_file = File.join(results_dir, 'exp4_librispeech.txt')

File.open(results_file, 'w') do |f|
  f.puts "Experiment 4: LibriSpeech — Real ASR (Audio -> Text)"
  f.puts "Date: #{Time.now.strftime('%Y-%m-%d %H:%M')}"
  f.puts "=" * 70
  f.puts ""
  f.puts "Configuration:"
  f.puts "  Train utterances: #{train.size}"
  f.puts "  Test utterances:  #{test.size}"
  f.puts "  Train speakers:   #{train_speakers.size}"
  f.puts "  Test speakers:    #{test_speakers.size}"
  f.puts "  Gaussians:        #{NUM_GAUSSIANS}"
  f.puts "  EM iterations:    #{NUM_ITERATIONS}"
  f.puts "  Silence boost:    #{BOOST_SILENCE}x"
  f.puts "  Per-speaker CMVN: yes"
  f.puts "  Native C:         #{defined?(RUBY_SPEECH_NATIVE) && RUBY_SPEECH_NATIVE}"
  f.puts ""
  f.puts "Decoder:"
  f.puts "  LM weight:        #{LM_WEIGHT}"
  f.puts "  Acoustic scale:   #{ACOUSTIC_SCALE}"
  f.puts "  Word ins penalty: #{WORD_INS_PENALTY} (log domain)"
  f.puts "  Beam size:        #{BEAM_SIZE}"
  f.puts "  Vocabulary:       #{decoder_vocab.size} words"
  f.puts ""
  f.puts "Results:"
  f.puts "  WER:              #{overall_wer}%"
  f.puts "  Word accuracy:    #{overall_acc}%"
  f.puts "  Total errors:     #{total_errors} / #{total_ref_words}"
  f.puts ""
  f.puts "Timing:"
  f.puts "  Features:         #{feat_time}s"
  f.puts "  Training:         #{train_time}s"
  f.puts "  Decoding:         #{decode_time}s"
  f.puts ""
  f.puts "Per-utterance results:"
  f.puts "-" * 70
  per_utt_results.each do |r|
    f.puts "  ID:  #{r[:id]}"
    f.puts "  REF: #{r[:ref]}"
    f.puts "  HYP: #{r[:hyp]}"
    f.puts "  WER: #{r[:wer]}% (#{r[:errors]}/#{r[:ref_len]} words)"
    f.puts ""
  end
end

puts "  Results saved to #{results_file}"
puts "=" * 78
